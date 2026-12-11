#include <charconv>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "cpu_solver.hpp"
#include "gpu_solver.hpp"
#include "io.hpp"
#include "validate.hpp"
#include "board.hpp"

namespace {
	void printUsage() {
		std::cerr << "Usage: sudoku method count input_file output_file\n"
			<< "  method: cpu or gpu; count: a positive integer\n";
	}

	bool isCorrectSolution(
		const sudoku::Board& input,
		const sudoku::Board& solution) {
		return sudoku::inputUnchanged(input, solution) &&
			sudoku::isValidSolution(solution);
	}
}

sudoku::SolveResult runCpu(
	const sudoku::Board& input_board,
	sudoku::Board& solution,
	double& cpu_time) {
	CpuSolver solver(input_board);
	const auto start_time = std::chrono::steady_clock::now();
	const sudoku::SolveResult solve_result = solver.solve();
	const auto end_time = std::chrono::steady_clock::now();
	cpu_time = std::chrono::duration<double, std::milli>(
		end_time - start_time).count();
	if (solve_result == sudoku::SolveResult::SOLVED) {
		solution = solver.getBoard();
	}
	return solve_result;
}

sudoku::SolveResult runGpu(
	const sudoku::Board& input_board,
	sudoku::Board& solution,
	double& gpu_time,
	GpuStats& gpu_stats,
	std::string& gpu_error) {
	GpuSolver solver;
	const auto start_time = std::chrono::steady_clock::now();
	const sudoku::SolveResult solve_result = solver.solve(input_board);
	const auto end_time = std::chrono::steady_clock::now();
	gpu_time = std::chrono::duration<double, std::milli>(
		end_time - start_time).count();
	gpu_stats = solver.getStats();
	gpu_error = solver.getErrorMessage();
	if (solve_result == sudoku::SolveResult::SOLVED) {
		solution = solver.getBoard();
	}
	return solve_result;
}

int main(int argc, char* argv[]) {
	if (argc != 5) {
		printUsage();
		return 1;
	}

	const std::string_view method = argv[1];
	const std::string_view count_text = argv[2];
	std::size_t count = 0;
	const auto count_end = count_text.data() + count_text.size();
	const auto [ptr, error] = std::from_chars(count_text.data(), count_end, count);
	if ((method != "cpu" && method != "gpu") ||
		error != std::errc{} || ptr != count_end || count == 0) {
		printUsage();
		return 1;
	}

	const std::filesystem::path input_file = argv[3];
	const std::filesystem::path output_file = argv[4];
	std::ifstream input(input_file, std::ios::binary);
	if (!input) {
		std::cerr << "Could not open input file: " << input_file << '\n';
		return 1;
	}

	std::vector<sudoku::Board> boards;
	for (std::size_t index = 0; index < count; ++index) {
		sudoku::Board board{};
		const sudoku::InputResult result = sudoku::loadBoard(input, board);
		if (!result.valid) {
			std::cerr << "Input line " << index + 1 << ": " << result.message << '\n';
			return 1;
		}
		if (!sudoku::isValidInput(board)) {
			std::cerr << "Input line " << index + 1 << ": invalid Sudoku givens.\n";
			return 1;
		}
		boards.push_back(board);
	}
	input.close();

	std::cout << "Solving " << count << " board(s) using " << method << ".\n";
	for (std::size_t index = 0; index < count; ++index) {
		sudoku::Board solved_board{};
		double solve_time = 0.0;
		GpuStats gpu_stats{};
		std::string gpu_error;
		const sudoku::SolveResult result = method == "gpu"
			? runGpu(boards[index], solved_board, solve_time, gpu_stats, gpu_error)
			: runCpu(boards[index], solved_board, solve_time);

		std::cout
			<< "Board " << index + 1 << '/' << count << ": " << solve_time << " ms";
		if (method == "gpu") {
			std::cout
				<< ", GPU device: " << gpu_stats.device_time_ms << " ms"
				<< ", BFS iterations: " << gpu_stats.bfs_iterations
				<< ", warp iterations: " << gpu_stats.warp_iterations
				<< ", thread iterations: " << gpu_stats.thread_iterations
				<< ", DFS launches: " << gpu_stats.dfs_launches
				<< ", DFS steps: " << gpu_stats.dfs_steps
				<< ", expanded states: " << gpu_stats.expanded_states
				<< ", peak frontier: " << gpu_stats.peak_frontier
				<< ", capacity: " << gpu_stats.capacity
				<< ", GPU DFS: " << (gpu_stats.used_gpu_dfs ? "yes" : "no");
		}
		std::cout << '\n';

		if (result == sudoku::SolveResult::ERROR) {
			std::cerr << "Board " << index + 1 << ": solver error";
			if (!gpu_error.empty()) std::cerr << ": " << gpu_error;
			std::cerr << '\n';
			return 1;
		}
		if (result == sudoku::SolveResult::INVALID_INPUT) {
			std::cerr << "Board " << index + 1 << ": invalid input.\n";
			return 1;
		}
		if (result == sudoku::SolveResult::UNSOLVABLE) {
			std::cerr << "Board " << index + 1 << ": no solution.\n";
			return 1;
		}
		if (!isCorrectSolution(boards[index], solved_board)) {
			std::cerr << "Board " << index + 1 << ": invalid solution.\n";
			return 1;
		}
		boards[index] = solved_board;
	}
	
	std::ofstream output(output_file, std::ios::binary);
	if (!output) {
		std::cerr << "Could not open output file: " << output_file << '\n';
		return 1;
	}
	for (const sudoku::Board& board : boards) {
		sudoku::printBoard(board, output);
	}
	output.close();
	if (!output) {
		std::cerr << "Could not write output file: " << output_file << '\n';
		return 1;
	}
	std::cout << "Wrote " << count << " solution(s) to " << output_file << '\n';
	return 0;
}

