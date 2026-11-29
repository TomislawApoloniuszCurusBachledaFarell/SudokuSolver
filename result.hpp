#pragma once
#include "board.hpp"
#include <string>

namespace sudoku {
	enum class SolveResult {
		SOLVED,
		UNSOLVABLE,
		INVALID_INPUT,
		ERROR
	};
}