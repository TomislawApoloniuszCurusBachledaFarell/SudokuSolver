#pragma once
#include "board.hpp"

namespace sudoku {
	bool isValidInput(const sudoku::Board& board);
	bool isValidSolution(const sudoku::Board& board);
	bool inputUnchanged(const sudoku::Board& original, const sudoku::Board& solved);
}