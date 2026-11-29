#pragma once
#include "board.hpp"
#include <array>
#include "result.hpp"

class CpuSolver {
private:
	struct SolverState
	{
		sudoku::Board board;
		std::array<std::uint16_t, sudoku::BOARD_SIZE> row_mask{};
		std::array<std::uint16_t, sudoku::BOARD_SIZE> col_mask{};
		std::array<std::uint16_t, sudoku::BOARD_SIZE> box_mask{};
	};
	SolverState state{};
	SolverState buildState(const sudoku::Board& board);

public:
	CpuSolver(const sudoku::Board& board);
	sudoku::SolveResult solve();
	sudoku::Board getBoard() const;

};