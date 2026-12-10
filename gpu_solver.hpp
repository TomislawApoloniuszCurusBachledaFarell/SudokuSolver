
#pragma once

#include "board.hpp"
#include "result.hpp"

#include <cstdint>
#include <string>

struct GpuStats {
	std::uint64_t expanded_states{};
	std::uint64_t dfs_steps{};
	std::uint32_t bfs_iterations{};
	std::uint32_t warp_iterations{};
	std::uint32_t thread_iterations{};
	std::uint32_t dfs_launches{};
	std::uint32_t peak_frontier{};
	std::uint32_t capacity{};
	double device_time_ms{};
	bool used_gpu_dfs{};
};

class GpuSolver {
private:
	sudoku::Board solved_board{};
	GpuStats stats{};
	std::string error_message;
	std::uint32_t capacity_limit{};

public:
	explicit GpuSolver(std::uint32_t capacity_limit = 0);
	sudoku::SolveResult solve(const sudoku::Board& board);
	sudoku::Board getBoard() const;
	const GpuStats& getStats() const;
	const std::string& getErrorMessage() const;
};