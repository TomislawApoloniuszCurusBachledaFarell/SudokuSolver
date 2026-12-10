#include "gpu_solver.hpp"

#include "packed_board.hpp"
#include "validate.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace {
	constexpr std::uint16_t ALL_DIGITS_MASK = 0x1FF;
	constexpr std::uint32_t THREADS_PER_BLOCK = 256;
	constexpr std::uint32_t WARP_SIZE = 32;
	constexpr std::uint32_t CHILDREN_PER_BOARD = 9;
	constexpr std::uint32_t MAX_FRONTIER_CAPACITY = 1'000'000;
	constexpr std::uint32_t DFS_STEPS_PER_LAUNCH = 128;
	constexpr std::uint32_t DFS_BLOCKS_PER_SM = 4;
	constexpr std::size_t MEMORY_PERCENT = 60;
	constexpr std::uint8_t INVALID_CELL = 0xFF;
	constexpr int MRV_KEY_NONE = 0x7FFFFFFF;

	constexpr std::uint8_t DFS_ACTIVE = 0;
	constexpr std::uint8_t DFS_DEAD = 1;
	constexpr std::uint8_t DFS_SOLVED = 2;
	constexpr std::uint8_t DFS_SELECT = 0;
	constexpr std::uint8_t DFS_TRY = 1;

	struct DeviceCounters {
		std::uint32_t compacted_count;
		std::uint32_t solved;
		std::uint32_t dfs_active;
		std::uint32_t error;
		unsigned long long dfs_steps;
	};

	struct DfsState {
		std::uint32_t words[sudoku::PACKED_WORD_COUNT];
		std::uint16_t row_mask[sudoku::BOARD_SIZE];
		std::uint16_t col_mask[sudoku::BOARD_SIZE];
		std::uint16_t box_mask[sudoku::BOARD_SIZE];
		std::uint16_t remaining_candidates[sudoku::BOARD_CELLS];
		std::uint8_t cell_stack[sudoku::BOARD_CELLS];
		std::uint8_t depth;
		std::uint8_t phase;
		std::uint8_t status;
	};

	bool setCudaError(cudaError_t status, const char* operation, std::string& error_message) {
		if (status == cudaSuccess) {
			return true;
		}
		error_message =	std::string(operation) + ": " + cudaGetErrorString(status);
		return false;
	}

	class DeviceBuffers {
	public:
		std::uint32_t* frontier{};
		std::uint32_t* raw_children{};
		std::uint32_t* solution{};
		std::uint16_t* candidate_masks{};
		std::uint8_t* mrv_cells{};
		std::uint8_t* valid_flags{};
		DfsState* dfs_states{};
		DeviceCounters* counters{};
		cudaStream_t stream{};
		cudaEvent_t start_event{};
		cudaEvent_t stop_event{};

		DeviceBuffers() = default;
		DeviceBuffers(const DeviceBuffers&) = delete;
		DeviceBuffers& operator=(const DeviceBuffers&) = delete;

		~DeviceBuffers() {
			if (stop_event != nullptr) cudaEventDestroy(stop_event);
			if (start_event != nullptr) cudaEventDestroy(start_event);
			if (counters != nullptr) cudaFree(counters);
			if (dfs_states != nullptr) cudaFree(dfs_states);
			if (valid_flags != nullptr) cudaFree(valid_flags);
			if (mrv_cells != nullptr) cudaFree(mrv_cells);
			if (candidate_masks != nullptr) cudaFree(candidate_masks);
			if (solution != nullptr) cudaFree(solution);
			if (raw_children != nullptr) cudaFree(raw_children);
			if (frontier != nullptr) cudaFree(frontier);
			if (stream != nullptr) cudaStreamDestroy(stream);
		}

		bool allocate(std::uint32_t capacity, std::uint32_t dfs_capacity, std::string& error_message)
		{
			const std::size_t frontier_bytes = static_cast<std::size_t>(capacity) *	sudoku::PACKED_WORD_COUNT *	sizeof(std::uint32_t);

			if (!setCudaError(
				cudaStreamCreate(&stream),
				"cudaStreamCreate",
				error_message))
			{
				return false;
			}
			if (!setCudaError(
				cudaEventCreate(&start_event),
				"cudaEventCreate(start)",
				error_message))
			{
				return false;
			}
			if (!setCudaError(
				cudaEventCreate(&stop_event),
				"cudaEventCreate(stop)",
				error_message))
			{
				return false;
			}
			if (!setCudaError(
				cudaMalloc(reinterpret_cast<void**>(&frontier), frontier_bytes),
				"cudaMalloc(frontier)",
				error_message))
			{
				return false;
			}
			if (!setCudaError(
				cudaMalloc(reinterpret_cast<void**>(&raw_children), frontier_bytes),
				"cudaMalloc(raw_children)",
				error_message))
			{
				return false;
			}
			if (!setCudaError(
				cudaMalloc(reinterpret_cast<void**>(&solution), sudoku::PACKED_WORD_COUNT * sizeof(std::uint32_t)),
				"cudaMalloc(solution)",
				error_message))
			{
				return false;
			}
			if (!setCudaError(
				cudaMalloc(reinterpret_cast<void**>(&candidate_masks), static_cast<std::size_t>(capacity) * sizeof(std::uint16_t)),
				"cudaMalloc(candidate_masks)",
				error_message))
			{
				return false;
			}
			if (!setCudaError(
				cudaMalloc(reinterpret_cast<void**>(&mrv_cells), static_cast<std::size_t>(capacity) * sizeof(std::uint8_t)),
				"cudaMalloc(mrv_cells)",
				error_message))
			{
				return false;
			}
			if (!setCudaError(
				cudaMalloc(reinterpret_cast<void**>(&valid_flags), static_cast<std::size_t>(capacity) * sizeof(std::uint8_t)),
				"cudaMalloc(valid_flags)",
				error_message))
			{
				return false;
			}
			if (!setCudaError(
				cudaMalloc(reinterpret_cast<void**>(&dfs_states), static_cast<std::size_t>(dfs_capacity) * sizeof(DfsState)),
				"cudaMalloc(dfs_states)",
				error_message))
			{
				return false;
			}
			return setCudaError(
				cudaMalloc(reinterpret_cast<void**>(&counters), sizeof(DeviceCounters)),
				"cudaMalloc(counters)",
				error_message);
		}
	};

	__device__ int deviceBoxIndex(int row, int col) {
		return (row / 3) * 3 + col / 3;
	}

	__device__ std::uint8_t getCell(const std::uint32_t* words, int index) 
	{
		const int word_index = index / sudoku::CELLS_PER_PACKED_WORD;
		const int shift = (index % sudoku::CELLS_PER_PACKED_WORD) * 4;
		return static_cast<std::uint8_t>((words[word_index] >> shift) & 0xFu);
	}

	__device__ void setCell(std::uint32_t* words, int index, std::uint8_t value) {
		const int word_index = index / sudoku::CELLS_PER_PACKED_WORD;
		const int shift = (index % sudoku::CELLS_PER_PACKED_WORD) * 4;
		const std::uint32_t mask = 0xFu << shift;
		words[word_index] = (words[word_index] & ~mask) | ((static_cast<std::uint32_t>(value) & 0xFu) << shift);
	}

	__device__ void loadBoard(const std::uint32_t* source, std::uint32_t capacity, std::uint32_t board_index, std::uint32_t* words) {
		for (int word = 0; word < sudoku::PACKED_WORD_COUNT; ++word) {
			words[word] = source[static_cast<std::size_t>(word) * capacity + board_index];
		}
	}

	__device__ void storeBoard(std::uint32_t* destination, std::uint32_t capacity, std::uint32_t board_index, const std::uint32_t* words) {
		for (int word = 0; word < sudoku::PACKED_WORD_COUNT; ++word) {
			destination[static_cast<std::size_t>(word) * capacity + board_index] = words[word];
		}
	}

	__device__ std::uint16_t candidateMask(int index, const std::uint16_t* row_mask, const std::uint16_t* col_mask,	const std::uint16_t* box_mask) {
		const int row = index / sudoku::BOARD_SIZE;
		const int col = index % sudoku::BOARD_SIZE;
		const std::uint16_t used = row_mask[row] |col_mask[col] | box_mask[deviceBoxIndex(row, col)];
		return static_cast<std::uint16_t>(~used) &	ALL_DIGITS_MASK;
	}

	__device__ void placeDigit(std::uint32_t* words, int index, int value, std::uint16_t* row_mask, std::uint16_t* col_mask, std::uint16_t* box_mask) {
		const int row = index / sudoku::BOARD_SIZE;
		const int col = index % sudoku::BOARD_SIZE;
		const std::uint16_t bit = static_cast<std::uint16_t>(1u << (value - 1));
		setCell(words, index, static_cast<std::uint8_t>(value));
		row_mask[row] |= bit;
		col_mask[col] |= bit;
		box_mask[deviceBoxIndex(row, col)] |= bit;
	}

	__device__ void removeDigit(std::uint32_t* words, int index, std::uint16_t* row_mask, std::uint16_t* col_mask, std::uint16_t* box_mask) {
		const int value = getCell(words, index);
		if (value == 0) return;
		const int row = index / sudoku::BOARD_SIZE;
		const int col = index % sudoku::BOARD_SIZE;
		const std::uint16_t bit = static_cast<std::uint16_t>(1u << (value - 1));
		setCell(words, index, 0);
		row_mask[row] &= static_cast<std::uint16_t>(~bit);
		col_mask[col] &= static_cast<std::uint16_t>(~bit);
		box_mask[deviceBoxIndex(row, col)] &= static_cast<std::uint16_t>(~bit);
	}

	__device__ bool buildMasks(const std::uint32_t* words, std::uint16_t* row_mask, std::uint16_t* col_mask, std::uint16_t* box_mask) {
		for (int index = 0; index < sudoku::BOARD_SIZE; ++index) {
			row_mask[index] = 0;
			col_mask[index] = 0;
			box_mask[index] = 0;
		}

		for (int index = 0; index < sudoku::BOARD_CELLS; ++index) {
			const int value = getCell(words, index);
			if (value == 0) continue;
			if (value > sudoku::BOARD_SIZE) return false;

			const int row = index / sudoku::BOARD_SIZE;
			const int col = index % sudoku::BOARD_SIZE;
			const int box = deviceBoxIndex(row, col);
			const std::uint16_t bit = static_cast<std::uint16_t>(1u << (value - 1));

			if ((row_mask[row] & bit) || (col_mask[col] & bit) || (box_mask[box] & bit)) {
				return false;
			}

			row_mask[row] |= bit;
			col_mask[col] |= bit;
			box_mask[box] |= bit;
		}
		return true;
	}

	__device__ void writeSolution(const std::uint32_t* words, std::uint32_t* solution, DeviceCounters* counters) {
		if (atomicCAS(&counters->solved, 0u, 1u) != 0u) {
			return;
		}
		for (int word = 0; word < sudoku::PACKED_WORD_COUNT; ++word) {
			solution[word] = words[word];
		}
	}
	
	// buduje maski i szuka opymalnego indeksu do wpisania cyfry (najmniej opcji)
	// przy nielegalnej lub do wolnego pola nie ma kandydatów nie ma rozwiązania - fałsz, INVALID_CELL
	// przy legalnym polu i jednym kandydacie wpisuje cyfrę i kontynuuje
	// przy legalnym polu i wielu kandydatach szuka najlepszego indeksu do wpisania cyfry - zwraca false, indeks i kandydatów
	// jak nie ma indeksu pustego to zwraca true (gotowa plansza)
	__device__ bool analyzeSequential(std::uint32_t* words, std::uint8_t& mrv_cell, std::uint16_t& mrv_candidates) {
		std::uint16_t row_mask[sudoku::BOARD_SIZE]{};
		std::uint16_t col_mask[sudoku::BOARD_SIZE]{};
		std::uint16_t box_mask[sudoku::BOARD_SIZE]{};

		if (!buildMasks(words, row_mask, col_mask, box_mask)) {
			mrv_cell = INVALID_CELL;
			mrv_candidates = 0;
			return false;
		}

		while (true) {
			bool changed = false;
			int best_index = -1;
			int best_count = 10;
			std::uint16_t best_candidates = 0;

			for (int index = 0;	index < sudoku::BOARD_CELLS; ++index) {
				if (getCell(words, index) != 0) continue;

				const std::uint16_t candidates = candidateMask(index, row_mask, col_mask, box_mask);
				if (candidates == 0) {
					mrv_cell = INVALID_CELL;
					mrv_candidates = 0;
					return false;
				}

				const int count = __popc(static_cast<unsigned int>(candidates));
				if (count == 1) {
					placeDigit(words, index, __ffs(static_cast<int>(candidates)), row_mask, col_mask, box_mask);
					changed = true;
				}
				else if (count < best_count) {
					best_index = index;
					best_candidates = candidates;
					best_count = count;
				}
					
			}

			if (changed) continue;
			if (best_index == -1) {
				mrv_cell = INVALID_CELL;
				mrv_candidates = 0;
				return true;
			}

			mrv_cell = static_cast<std::uint8_t>(best_index);
			mrv_candidates = best_candidates;
			return false;
		}
	}

	// BFS, używany gdy jest wiele plansz do analizy (1 plansza na wątek)
	// każdy wątek wpisuje możliwe cyfry do najlepszego indeksu i wpisuje do tablic na indeks analizowanej planszy
	// jeśli jest już rozwiązane to wpisuje do listy rozwiązań
	__global__ void analyzeFrontierHigh(std::uint32_t* frontier,
										std::uint32_t frontier_count,
										std::uint32_t capacity,
										std::uint8_t* mrv_cells,
										std::uint16_t* candidate_masks,
										std::uint32_t* solution,
										DeviceCounters* counters) 
	{
		const std::uint32_t board_index = blockIdx.x * blockDim.x + threadIdx.x;
		if (board_index >= frontier_count) return;

		std::uint32_t words[sudoku::PACKED_WORD_COUNT];
		loadBoard(frontier, capacity, board_index, words);

		std::uint8_t mrv_cell = INVALID_CELL;
		std::uint16_t candidates = 0;
		const bool solved = analyzeSequential(words, mrv_cell, candidates);

		storeBoard(frontier, capacity, board_index, words);
		mrv_cells[board_index] = mrv_cell;
		candidate_masks[board_index] = candidates;
		if (solved) {
			writeSolution(words, solution, counters);
		}
	}
	
	// BFS, używany gdy jest mało plansz do analizy (wiele wątków na planszę)
	// 27 wątków tworzy maski bitowe, następnie wszystkie wątki szukają najlepszego indeksu by wpisać cyfrę
	// każdy wątek z bloku sprawdza 2-3 pola na planszy. Wyniki trafiają do wątku 0 sprawdza on poprawność i wybiera:
	// jeśli żąden wątek nie trafił na puste to jest rozwiązane - 11 wątków wpisuje je do tablicy rozwiązań (każdy po słowie)
	// jeśli któryś wątek trafił na puste bez kandydata to invalid = 1, wątek 0 wpisuje INVALID_CELL i 0 i wychodzą(błędna plansza)
	// jeśli znaleziono pole z 1 kandydatem to wpisuje cyfrę i kontynuuje
	// jeśli znaleziono pole z wieloma kandydatami to rozpakujemy indeks z best key = count << 8 | index
	// dopisujemy z kandydatami do mrv_cells i candidate_masks
	__global__ void analyzeFrontierLow(	std::uint32_t* frontier,
										std::uint32_t frontier_count,
										std::uint32_t capacity,
										std::uint8_t* mrv_cells,
										std::uint16_t* candidate_masks,
										std::uint32_t* solution,
										DeviceCounters* counters) 
	{
		const std::uint32_t board_index = blockIdx.x;
		const int lane = threadIdx.x;
		if (board_index >= frontier_count) {
			return;
		}

		__shared__ std::uint32_t words[sudoku::PACKED_WORD_COUNT];
		__shared__ std::uint16_t row_mask[sudoku::BOARD_SIZE];
		__shared__ std::uint16_t col_mask[sudoku::BOARD_SIZE];
		__shared__ std::uint16_t box_mask[sudoku::BOARD_SIZE];
		__shared__ int invalid;
		__shared__ int loop_state;
		__shared__ int solution_owner;
		int apply_cell;
		int apply_digit;
		int best_key;

		if (lane == 0) {
			invalid = 0;
			loop_state = 0;
			best_key = MRV_KEY_NONE;
			solution_owner = 0;
			apply_cell = 0;
			apply_digit = 0;
		}
		if (lane < sudoku::PACKED_WORD_COUNT) {
			words[lane] = frontier[static_cast<std::size_t>(lane) * capacity + board_index];
		}
		__syncthreads();

		int local_invalid = 0;
		if (lane < 27) {
			const int category = lane / sudoku::BOARD_SIZE;
			const int unit = lane % sudoku::BOARD_SIZE;
			std::uint16_t mask = 0;

			for (int position = 0; position < sudoku::BOARD_SIZE; ++position) {
				int index = 0;
				if (category == 0) {
					index = unit * sudoku::BOARD_SIZE + position;
				}
				else if (category == 1) {
					index = position * sudoku::BOARD_SIZE + unit;
				}
				else {
					const int row = (unit / 3) * 3 + position / 3;
					const int col = (unit % 3) * 3 + position % 3;
					index = row * sudoku::BOARD_SIZE + col;
				}

				const int value = getCell(words, index);
				if (value == 0) continue;
				if (value > sudoku::BOARD_SIZE) {
					local_invalid = 1;
					continue;
				}
				const std::uint16_t bit = static_cast<std::uint16_t>(1u << (value - 1));
				if (mask & bit) {
					local_invalid = 1;
				}
				mask |= bit;
			}

			if (category == 0) row_mask[unit] = mask;
			else if (category == 1) col_mask[unit] = mask;
			else box_mask[unit] = mask;
		}
		local_invalid = __any_sync(0xFFFFFFFFu, local_invalid != 0);
		if (lane == 0) {
			invalid = local_invalid;
		}
		__syncthreads();

		if (invalid != 0) {
			if (lane == 0) {
				mrv_cells[board_index] = INVALID_CELL;
				candidate_masks[board_index] = 0;
			}
			return;
		}

		while (true) {
			int local_single = sudoku::BOARD_CELLS;
			int local_key = MRV_KEY_NONE;
			local_invalid = 0;

			for (int index = lane; index < sudoku::BOARD_CELLS; index += WARP_SIZE) {
				if (getCell(words, index) != 0) continue;
				const std::uint16_t candidates = candidateMask(index, row_mask, col_mask, box_mask);
				const int count = __popc(static_cast<unsigned int>(candidates));
				if (count == 0) {
					local_invalid = 1;
				}
				else if (count == 1) {
					local_single = min(local_single, index);
				}
				else {
					const int key = (count << 8) | index;
					local_key = min(local_key, key);
				}
			}

			local_invalid = __any_sync(0xFFFFFFFFu, local_invalid != 0);
			for (int offset = 16; offset > 0; offset /= 2) {
				local_single = min(local_single, __shfl_down_sync(0xFFFFFFFFu, local_single, offset));
				local_key = min(local_key, __shfl_down_sync(0xFFFFFFFFu, local_key, offset));
			}

			if (lane == 0) {
				if (local_invalid != 0) {
					loop_state = -1;
				}
				else if (local_single < sudoku::BOARD_CELLS) {
					apply_cell = local_single;
					apply_digit = __ffs(static_cast<int>(candidateMask(local_single, row_mask, col_mask, box_mask)));
					loop_state = 1;
				}
				else {
					best_key = local_key;
					loop_state = 0;
				}
			}
			__syncthreads();

			if (loop_state < 0) {
				if (lane == 0) {
					mrv_cells[board_index] = INVALID_CELL;
					candidate_masks[board_index] = 0;
				}
				return;
			}
			if (loop_state == 0) {
				break;
			}

			if (lane == 0) {
				placeDigit(words, apply_cell, apply_digit, row_mask, col_mask, box_mask);
			}
			__syncthreads();
		}

		if (lane < sudoku::PACKED_WORD_COUNT) {
			frontier[static_cast<std::size_t>(lane) * capacity + board_index] = words[lane];
		}

		if (lane == 0) {
			if (best_key == MRV_KEY_NONE) {
				mrv_cells[board_index] = INVALID_CELL;
				candidate_masks[board_index] = 0;
				solution_owner = atomicCAS(&counters->solved, 0u, 1u) == 0u;
			}
			else {
				const int best_index = best_key & 0xFF;
				mrv_cells[board_index] = static_cast<std::uint8_t>(best_index);
				candidate_masks[board_index] = candidateMask(best_index, row_mask, col_mask, box_mask);
			}
		}
		__syncthreads();

		if (solution_owner != 0 && lane < sudoku::PACKED_WORD_COUNT) {
			solution[lane] = words[lane];
		}
	}

	// GenerateChildren, generuje potencjalne dzieci planszy ze znalezionym wcześniej mrv_cell i candidate_mask
	// każdy wątek z bloku odpowiada za 1 z 9 potencjalnych dzieci planszy raw_index/CHILDREN_PER_BOARD
	// każdy wątek dobiera odpowiednią cyfrę (od 1 do 9) i patrzy czy da się ją wstawić na optymalne pole rodzica
	// jeśli nie to ta cyfra jest błędna, wątek wychodzi z valid_flags = 0
	// jeśli cyfra pasuje to wpisuje ją do planszy i zapisuje do tablicy dzieci
	// wychodzi z valid_flags = 1
	__global__ void generateChildren(const std::uint32_t* frontier,
									std::uint32_t frontier_count,
									std::uint32_t* raw_children,
									std::uint32_t capacity,
									const std::uint8_t* mrv_cells,
									const std::uint16_t* candidate_masks,
									std::uint8_t* valid_flags) 
	{
		const std::uint32_t raw_index =	blockIdx.x * blockDim.x + threadIdx.x;
		const std::uint32_t raw_count =	frontier_count * CHILDREN_PER_BOARD;
		if (raw_index >= raw_count) return;

		valid_flags[raw_index] = 0;
		const std::uint32_t parent = raw_index / CHILDREN_PER_BOARD;
		const int digit = static_cast<int>(raw_index % CHILDREN_PER_BOARD) + 1;
		const std::uint16_t digit_bit =	static_cast<std::uint16_t>(1u << (digit - 1));
		if (mrv_cells[parent] == INVALID_CELL || (candidate_masks[parent] & digit_bit) == 0) {
			return;
		}

		std::uint32_t words[sudoku::PACKED_WORD_COUNT];
		loadBoard(frontier, capacity, parent, words);
		setCell(words, mrv_cells[parent], static_cast<std::uint8_t>(digit));
		storeBoard(raw_children, capacity, raw_index, words);
		valid_flags[raw_index] = 1;
	}

	// ValidateChildren, sprawdza poprawność wygenerowanych planszy potomnych (dzieci)
	// Jednowątkowa wersja validateChildren, używana gdy jest wiele plansz do analizy (1 plansza na wątek)
	// każdy wątek sprawdza poprawność swojej planszy i ustawia valid_flags = 0 jeśli jest błędna
	__global__ void validateChildrenHigh(const std::uint32_t* raw_children,
										std::uint32_t raw_count,
										std::uint32_t capacity,
										std::uint8_t* valid_flags) 
	{
		const std::uint32_t board_index = blockIdx.x * blockDim.x + threadIdx.x;
		if (board_index >= raw_count ||
			valid_flags[board_index] == 0) {
			return;
		}

		std::uint32_t words[sudoku::PACKED_WORD_COUNT];
		std::uint16_t row_mask[sudoku::BOARD_SIZE]{};
		std::uint16_t col_mask[sudoku::BOARD_SIZE]{};
		std::uint16_t box_mask[sudoku::BOARD_SIZE]{};
		loadBoard(raw_children, capacity, board_index, words);
		if (!buildMasks(words, row_mask, col_mask, box_mask)) {
			valid_flags[board_index] = 0;
		}
	}

	// Wielowątkowa wersja validateChildren, używana gdy jest mało plansz do analizy (wiele wątków na planszę)
	// 27 wątków sprawdza poprawność swojej planszy i ustawia local_invalid = 1 jeśli jest błędna
	// wątek 0 sprawdz poprawność i ustawia valid_flags = 0 jeśli jest błędna
	__global__ void validateChildrenLow(const std::uint32_t* raw_children,
										std::uint32_t raw_count,
										std::uint32_t capacity,
										std::uint8_t* valid_flags) 
	{
		const std::uint32_t board_index = blockIdx.x;
		const int lane = threadIdx.x;
		if (board_index >= raw_count ||	valid_flags[board_index] == 0) {
			return;
		}

		__shared__ std::uint32_t words[sudoku::PACKED_WORD_COUNT];

		if (lane < sudoku::PACKED_WORD_COUNT) {
			words[lane] = raw_children[static_cast<std::size_t>(lane) * capacity + board_index];
		}
		__syncthreads();

		int local_invalid = 0;
		if (lane < 27) {
			const int category = lane / sudoku::BOARD_SIZE;
			const int unit = lane % sudoku::BOARD_SIZE;
			std::uint16_t mask = 0;

			for (int position = 0; position < sudoku::BOARD_SIZE; ++position) {
				int index = 0;
				if (category == 0) {
					index = unit * sudoku::BOARD_SIZE + position;
				}
				else if (category == 1) {
					index = position * sudoku::BOARD_SIZE + unit;
				}
				else {
					const int row = (unit / 3) * 3 + position / 3;
					const int col = (unit % 3) * 3 + position % 3;
					index = row * sudoku::BOARD_SIZE + col;
				}

				const int value = getCell(words, index);
				if (value == 0) continue;
				if (value > sudoku::BOARD_SIZE) {
					local_invalid = 1;
					continue;
				}
				const std::uint16_t bit = static_cast<std::uint16_t>(1u << (value - 1));
				if (mask & bit) {
					local_invalid = 1;
				}
				mask |= bit;
			}
		}
		local_invalid = __any_sync(0xFFFFFFFFu, local_invalid != 0);
		if (lane == 0 && local_invalid != 0) {
			valid_flags[board_index] = 0;
		}
	}

	// funkcja kompaktująca tablicę zwalidowanych dzieci i przepisująca na planszę frontier
	// każdy wątek sprawdza valid_flag swojej planszy i jeśli jest 1 to przepisuje ją atomowo na planszę frontier
	__global__ void compactChildren(const std::uint32_t* raw_children,
									std::uint32_t raw_count,
									std::uint32_t* frontier,
									std::uint32_t capacity,
									const std::uint8_t* valid_flags,
									DeviceCounters* counters) 
	{
		const std::uint32_t raw_index = blockIdx.x * blockDim.x + threadIdx.x;
		if (raw_index >= raw_count || valid_flags[raw_index] == 0) {
			return;
		}

		const std::uint32_t destination = atomicAdd(&counters->compacted_count, 1u);
		for (int word = 0; word < sudoku::PACKED_WORD_COUNT; ++word) {
			frontier[static_cast<std::size_t>(word) * capacity + destination] = raw_children[static_cast<std::size_t>(word) * capacity + raw_index];
		}
	}

	__global__ void initializeDfsStates(const std::uint32_t* frontier,
										std::uint32_t capacity,
										std::uint32_t source_offset,
										std::uint32_t state_count,
										DfsState* states,
										DeviceCounters* counters) 
	{
		const std::uint32_t state_index = blockIdx.x * blockDim.x + threadIdx.x;
		if (state_index >= state_count) return;

		DfsState state{};
		loadBoard(frontier, capacity, source_offset + state_index, state.words);
		state.depth = 0;
		state.phase = DFS_SELECT;
		state.status = DFS_ACTIVE;

		if (!buildMasks(state.words, state.row_mask, state.col_mask, state.box_mask)) {
			state.status = DFS_DEAD;
			atomicSub(&counters->dfs_active,  1u);
		}
		states[state_index] = state;
	}

	// Funkcja DFS wykonywana gdy nie można rozdzielić planszy używając BFS na więcej przez limit
	// każdy wątek ma jedną planszę dla której wykonuje jedną z dwóch faz w pętli do znalezienia rozwiązania
	// lub przekroczenia limitu kroków:
	// DFS_SELECT - szuka najlepszego indeksu do wpisania cyfry, analogicznie do innych funkcji analizy planszy.
	// Przy znalezieniu wolnego pola z kandydatem przechodzi do DFS_TRY schodząc wgłąb.
	// Jeśli znaleziono sprzeczność to idzie do bloku DFS_TRY by wyjść ze złej gałęzi i próbować innej cyfry.
	// Jeśli znaleziono rozwiązanie to zapisuje do tablicy rozwiązań i wychodzi.
	// DFS_TRY - wstawia kolejne możliwe cyfry z poziomu wyżej w wolne pole poziomu wyżej, usuwa tę cyfrę z kandydatów poziomu wyżej
	// i następnie przechodzi do DFS_SELECT.
	// Jeśli DFS_TRY nie znajdzie kandydata to idzie do bloku DFS_TRY poziom wyżej by wyjść ze ślepego zaułku
	// Przy przekroczeniu limitu kroków bez rozwiązania zapisuje stan rekurencji do tablicy states i wychodzi.
	__global__ void dfsStepBounded(	DfsState* states,
									std::uint32_t state_count,
									std::uint32_t* solution,
									DeviceCounters* counters,
									std::uint32_t max_steps) 
	{
		const std::uint32_t state_index = blockIdx.x * blockDim.x + threadIdx.x;
		if (state_index >= state_count) return;

		DfsState state = states[state_index];
		if (state.status != DFS_ACTIVE) return;

		unsigned long long completed_steps = 0;
		for (std::uint32_t step = 0; step < max_steps; ++step) {
			if (atomicAdd(&counters->solved, 0u) != 0u) break;
			++completed_steps;

			if (state.phase == DFS_SELECT) {
				int best_index = -1;
				int best_count = 10;
				std::uint16_t best_candidates = 0;
				bool contradiction = false;

				for (int index = 0; index < sudoku::BOARD_CELLS; ++index) {
					if (getCell(state.words, index) != 0) continue;
					const std::uint16_t candidates = candidateMask(index, state.row_mask, state.col_mask, state.box_mask);
					if (candidates == 0) {
						contradiction = true;
						break;
					}
					const int count = __popc(static_cast<unsigned int>(candidates));
					if (count < best_count) {
						best_index = index;
						best_count = count;
						best_candidates = candidates;
					}
				}

				if (contradiction) {
					state.phase = DFS_TRY;
					if (state.depth == 0) {
						state.status = DFS_DEAD;
						atomicSub(&counters->dfs_active, 1u);
						break;
					}
					continue;
				}

				if (best_index == -1) {
					if (atomicCAS(&counters->solved, 0u, 1u) == 0u) {
						for (int word = 0; word < sudoku::PACKED_WORD_COUNT; ++word) {
							solution[word] = state.words[word];
						}
					}
					state.status = DFS_SOLVED;
					atomicSub(&counters->dfs_active, 1u);
					break;
				}

				if (state.depth >= sudoku::BOARD_CELLS) {
					state.status = DFS_DEAD;
					atomicExch(&counters->error, 1u);
					atomicSub(&counters->dfs_active, 1u);
					break;
				}

				state.cell_stack[state.depth] = static_cast<std::uint8_t>(best_index);
				state.remaining_candidates[state.depth] = best_candidates;
				++state.depth;
				state.phase = DFS_TRY;
			}
			else {
				if (state.depth == 0) {
					state.status = DFS_DEAD;
					atomicSub(&counters->dfs_active, 1u);
					break;
				}

				const int frame = state.depth - 1;
				const int cell = state.cell_stack[frame];
				removeDigit(state.words, cell, state.row_mask, state.col_mask, state.box_mask);

				std::uint16_t candidates = state.remaining_candidates[frame];
				if (candidates == 0) {
					--state.depth;
					state.phase = DFS_TRY;
					continue;
				}

				const int bit_index = __ffs(static_cast<int>(candidates)) - 1;
				state.remaining_candidates[frame] = static_cast<std::uint16_t>(candidates & (candidates - 1));
				placeDigit(state.words, cell, bit_index + 1, state.row_mask, state.col_mask, state.box_mask);
				state.phase = DFS_SELECT;
			}
		}

		if (completed_steps != 0) {
			atomicAdd(&counters->dfs_steps, completed_steps);
		}
		states[state_index] = state;
	}

	bool calculateCapacity(std::uint32_t capacity_limit, std::uint32_t& capacity, std::string& error_message) {
		std::size_t free_memory = 0;
		std::size_t total_memory = 0;
		if (!setCudaError(cudaMemGetInfo(&free_memory, &total_memory), "cudaMemGetInfo", error_message)) 
		{
			return false;
		}

		const std::size_t budget = free_memory * MEMORY_PERCENT / 100;
		const std::size_t bytes_per_slot = 2 * sudoku::PACKED_WORD_COUNT * sizeof(std::uint32_t) + sizeof(std::uint16_t) + 2 * sizeof(std::uint8_t);
		std::size_t calculated_capacity = budget / bytes_per_slot;
		calculated_capacity = std::min(calculated_capacity, static_cast<std::size_t>(MAX_FRONTIER_CAPACITY));

		if (capacity_limit != 0) {
			calculated_capacity = std::min(calculated_capacity, static_cast<std::size_t>(capacity_limit));
		}
		if (calculated_capacity == 0) {
			error_message =	"Not enough GPU memory for the frontier.";
			return false;
		}

		capacity = static_cast<std::uint32_t>(calculated_capacity);
		return true;
	}

	bool addElapsedTime(DeviceBuffers& buffers, double& total_time, std::string& error_message) {
		float elapsed_time = 0.0f;
		if (!setCudaError(cudaEventElapsedTime(&elapsed_time, buffers.start_event, buffers.stop_event), "cudaEventElapsedTime", error_message)) {
			return false;
		}
		total_time += elapsed_time;
		return true;
	}

	bool copySolution(DeviceBuffers& buffers, sudoku::Board& solution, std::string& error_message) {
		sudoku::PackedBoard packed{};
		if (!setCudaError(
				cudaMemcpyAsync(packed.words.data(), buffers.solution, sudoku::PACKED_WORD_COUNT * sizeof(std::uint32_t), cudaMemcpyDeviceToHost, buffers.stream),
				"cudaMemcpyAsync(solution)",
				error_message)) 
		{
			return false;
		}

		if (!setCudaError(cudaStreamSynchronize(buffers.stream), "cudaStreamSynchronize(solution)", error_message)) {
			return false;
		}
		solution = sudoku::unpackBoard(packed);
		return true;
	}

	// funkcja zlecająca DFS dla każdej planszy na frontier
	// plansze są dzielone na batchy o dfs_capacity plansz i każda plansza z batcha jest przetwarzana przez 1 wątek
	// wątek inicjuje stany DFS dla każdej planszy w batch i uruchamia DFS dla każdej planszy w batch.
	// jeśli DFS znajdzie rozwiązanie to zapisuje do tablicy rozwiązań i funkcja kończy działanie.
	// jeśli nie to przelicza kolejny batch i powtarza proces.
	// przy braku rozwiązaniach w batchach kończy działanie z UNSOLVABLE.
	sudoku::SolveResult runGpuDfs(	DeviceBuffers& buffers,
									std::uint32_t frontier_count,
									std::uint32_t capacity,
									std::uint32_t dfs_capacity,
									sudoku::Board& solution,
									GpuStats& stats,
									std::string& error_message) 
	{
		stats.used_gpu_dfs = true;

		for (std::uint32_t batch_offset = 0; batch_offset < frontier_count; batch_offset += dfs_capacity) {
			const std::uint32_t batch_count = std::min(dfs_capacity, frontier_count - batch_offset);
			DeviceCounters counters{};
			counters.dfs_active = batch_count;

			if (!setCudaError(
				cudaMemcpyAsync(buffers.counters, &counters, sizeof(DeviceCounters), cudaMemcpyHostToDevice, buffers.stream),
				"cudaMemcpyAsync(dfs counters)",
				error_message)) 
			{
				return sudoku::SolveResult::ERROR;
			}

			if (!setCudaError(cudaEventRecord(buffers.start_event, buffers.stream), "cudaEventRecord(dfs init start)", error_message)) {
				return sudoku::SolveResult::ERROR;
			}

			const std::uint32_t block_count = (batch_count + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
			initializeDfsStates<<<block_count, THREADS_PER_BLOCK, 0, buffers.stream>>>(	buffers.frontier,
																						capacity,
																						batch_offset,
																						batch_count,
																						buffers.dfs_states,
																						buffers.counters);

			if (!setCudaError(cudaGetLastError(), "initializeDfsStates", error_message)) {
				return sudoku::SolveResult::ERROR;
			}
			if (!setCudaError(cudaEventRecord(buffers.stop_event, buffers.stream), "cudaEventRecord(dfs init stop)", error_message)) {
				return sudoku::SolveResult::ERROR;
			}
			if (!setCudaError(
				cudaMemcpyAsync(&counters, buffers.counters, sizeof(DeviceCounters), cudaMemcpyDeviceToHost, buffers.stream),
				"cudaMemcpyAsync(dfs init result)",
				error_message)) 
			{
				return sudoku::SolveResult::ERROR;
			}
			if (!setCudaError(cudaStreamSynchronize(buffers.stream), "cudaStreamSynchronize(dfs init)", error_message)) {
				return sudoku::SolveResult::ERROR;
			}
			if (!addElapsedTime(buffers, stats.device_time_ms, error_message)) {
				return sudoku::SolveResult::ERROR;
			}

			while (counters.dfs_active != 0 && counters.solved == 0) {
				if (!setCudaError(cudaEventRecord(buffers.start_event, buffers.stream), "cudaEventRecord(dfs start)", error_message)) {
					return sudoku::SolveResult::ERROR;
				}

				dfsStepBounded<<<block_count, THREADS_PER_BLOCK, 0, buffers.stream>>>(	buffers.dfs_states,
																						batch_count,
																						buffers.solution,
																						buffers.counters,
																						DFS_STEPS_PER_LAUNCH);

				if (!setCudaError(cudaGetLastError(), "dfsStepBounded", error_message)) {
					return sudoku::SolveResult::ERROR;
				}
				if (!setCudaError(cudaEventRecord(buffers.stop_event, buffers.stream), "cudaEventRecord(dfs stop)", error_message)) {
					return sudoku::SolveResult::ERROR;
				}
				if (!setCudaError(
					cudaMemcpyAsync(&counters, buffers.counters, sizeof(DeviceCounters), cudaMemcpyDeviceToHost, buffers.stream),
					"cudaMemcpyAsync(dfs result)",
					error_message)) {
					return sudoku::SolveResult::ERROR;
				}
				if (!setCudaError(cudaStreamSynchronize(buffers.stream), "cudaStreamSynchronize(dfs)", error_message)) {
					return sudoku::SolveResult::ERROR;
				}
				if (!addElapsedTime(buffers, stats.device_time_ms, error_message)) {
					return sudoku::SolveResult::ERROR;
				}
				++stats.dfs_launches;
			}

			stats.dfs_steps += counters.dfs_steps;
			if (counters.error != 0) {
				error_message = "Invalid DFS state.";
				return sudoku::SolveResult::ERROR;
			}
			if (counters.solved != 0) {
				if (!copySolution(buffers, solution, error_message)) {
					return sudoku::SolveResult::ERROR;
				}
				return sudoku::SolveResult::SOLVED;
			}
		}

		return sudoku::SolveResult::UNSOLVABLE;
	}
}

GpuSolver::GpuSolver(std::uint32_t capacity_limit)
	: capacity_limit(capacity_limit) {
}

// Główny solver na GPU, wywołuje BFS i DFS w zależności od liczby aktywnych planszy
// najpierw ustala progi przełączania między multi thread BFS, single thread BFS i DFS.
// następnie zaczyna pętlę dopóki nie znaleziono rozwiązania lub są niezbadane plansze na frontier.
// jeśli jest zbyt wiele plansz na któryś z BFS to przełącza się i zwraca wynik z DFS
// w przeciwnym przypadku wybiera odpowiedni BFS, znajduje odpowiednie pola mrv_cells i candidate_masks,
// generuje z nich dzieci, waliduje je i kompaktuje na planszę frontier, na podstawie której wykona następną iterację pętli.
sudoku::SolveResult GpuSolver::solve(const sudoku::Board& board) {
	solved_board = {};
	stats = {};
	error_message.clear();

	if (!sudoku::isValidInput(board)) {
		error_message = "Invalid input board.";
		return sudoku::SolveResult::INVALID_INPUT;
	}
	if (!setCudaError(cudaSetDevice(0), "cudaSetDevice", error_message)) {
		return sudoku::SolveResult::ERROR;
	}

	cudaDeviceProp device_properties{};
	if (!setCudaError(cudaGetDeviceProperties(&device_properties, 0), "cudaGetDeviceProperties", error_message)) {
		return sudoku::SolveResult::ERROR;
	}

	std::uint32_t capacity = 0;
	if (!calculateCapacity(capacity_limit, capacity, error_message)) {
		return sudoku::SolveResult::ERROR;
	}
	stats.capacity = capacity;

	const std::uint32_t sm_count = static_cast<std::uint32_t>(std::max(device_properties.multiProcessorCount, 1));
	const std::uint32_t low_frontier_threshold = std::max(1u, sm_count * DFS_BLOCKS_PER_SM);
	const std::uint32_t dfs_seed_target = std::min(capacity, std::max(THREADS_PER_BLOCK, sm_count * THREADS_PER_BLOCK));
	const std::uint32_t dfs_capacity = std::min(capacity, std::max(THREADS_PER_BLOCK, sm_count * THREADS_PER_BLOCK * DFS_BLOCKS_PER_SM));

	DeviceBuffers buffers;
	if (!buffers.allocate(capacity, dfs_capacity, error_message)) {
		return sudoku::SolveResult::ERROR;
	}

	const sudoku::PackedBoard packed = sudoku::packBoard(board);
	if (!setCudaError(
		cudaMemcpy2DAsync(
			buffers.frontier,
			static_cast<std::size_t>(capacity) *
				sizeof(std::uint32_t),
			packed.words.data(),
			sizeof(std::uint32_t),
			sizeof(std::uint32_t),
			sudoku::PACKED_WORD_COUNT,
			cudaMemcpyHostToDevice,
			buffers.stream),
		"cudaMemcpy2DAsync(input)",
		error_message)) 
	{
		return sudoku::SolveResult::ERROR;
	}

	std::uint32_t frontier_count = 1;
	while (frontier_count != 0) {
		stats.peak_frontier = std::max(stats.peak_frontier, frontier_count);

		if (capacity < CHILDREN_PER_BOARD || frontier_count > capacity / CHILDREN_PER_BOARD || frontier_count >= dfs_seed_target) {
			return runGpuDfs(buffers, frontier_count, capacity, dfs_capacity, solved_board, stats, error_message);
		}

		const std::uint32_t raw_count =	frontier_count * CHILDREN_PER_BOARD;
		if (!setCudaError(
			cudaMemsetAsync(buffers.counters, 0, sizeof(DeviceCounters), buffers.stream),
			"cudaMemsetAsync(counters)",
			error_message)) 
		{
			return sudoku::SolveResult::ERROR;
		}
		if (!setCudaError(
			cudaEventRecord(
				buffers.start_event,
				buffers.stream),
			"cudaEventRecord(bfs start)",
			error_message)) {
			return sudoku::SolveResult::ERROR;
		}

		const bool use_warp_mode = frontier_count < low_frontier_threshold;
		if (use_warp_mode) {
			analyzeFrontierLow<<<frontier_count, WARP_SIZE, 0, buffers.stream>>>(
					buffers.frontier, frontier_count, capacity, buffers.mrv_cells, buffers.candidate_masks, buffers.solution, buffers.counters);
			++stats.warp_iterations;
		}
		else {
			const std::uint32_t analyze_blocks = (frontier_count + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
			analyzeFrontierHigh<<<analyze_blocks, THREADS_PER_BLOCK, 0, buffers.stream>>>(
					buffers.frontier, frontier_count, capacity, buffers.mrv_cells, buffers.candidate_masks, buffers.solution, buffers.counters);
			++stats.thread_iterations;
		}

		const std::uint32_t raw_blocks = (raw_count + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
		generateChildren<<<raw_blocks, THREADS_PER_BLOCK, 0, buffers.stream>>>(
					buffers.frontier, frontier_count, buffers.raw_children, capacity, buffers.mrv_cells, buffers.candidate_masks, buffers.valid_flags);

		if (raw_count < low_frontier_threshold) {
			validateChildrenLow<<<raw_count, WARP_SIZE, 0, buffers.stream>>>(
					buffers.raw_children, raw_count, capacity, buffers.valid_flags);
		}
		else {
			validateChildrenHigh<<<raw_blocks, THREADS_PER_BLOCK, 0, buffers.stream>>>(
					buffers.raw_children, raw_count, capacity, buffers.valid_flags);
		}

		compactChildren<<< raw_blocks, THREADS_PER_BLOCK, 0, buffers.stream>>>(
				buffers.raw_children, raw_count, buffers.frontier, capacity, buffers.valid_flags, buffers.counters);

		if (!setCudaError(cudaGetLastError(), "BFS kernels", error_message)) {
			return sudoku::SolveResult::ERROR;
		}
		if (!setCudaError(cudaEventRecord(buffers.stop_event, buffers.stream), "cudaEventRecord(bfs stop)", error_message)) {
			return sudoku::SolveResult::ERROR;
		}

		DeviceCounters counters{};
		if (!setCudaError(
			cudaMemcpyAsync(&counters, buffers.counters, sizeof(DeviceCounters), cudaMemcpyDeviceToHost, buffers.stream),
			"cudaMemcpyAsync(bfs counters)",
			error_message)) 
		{
			return sudoku::SolveResult::ERROR;
		}
		if (!setCudaError(cudaStreamSynchronize(buffers.stream), "cudaStreamSynchronize(bfs)", error_message)) {
			return sudoku::SolveResult::ERROR;
		}
		if (!addElapsedTime(buffers, stats.device_time_ms, error_message)) {
			return sudoku::SolveResult::ERROR;
		}

		++stats.bfs_iterations;
		stats.expanded_states += frontier_count;

		if (counters.solved != 0) {
			if (!copySolution(buffers, solved_board, error_message)) {
				return sudoku::SolveResult::ERROR;
			}
			return sudoku::SolveResult::SOLVED;
		}
		if (counters.compacted_count == 0) {
			return sudoku::SolveResult::UNSOLVABLE;
		}

		frontier_count = counters.compacted_count;
	}

	return sudoku::SolveResult::UNSOLVABLE;
}

sudoku::Board GpuSolver::getBoard() const {
	return solved_board;
}

const GpuStats& GpuSolver::getStats() const {
	return stats;
}

const std::string& GpuSolver::getErrorMessage() const {
	return error_message;
}
