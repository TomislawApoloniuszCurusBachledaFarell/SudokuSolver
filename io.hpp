#pragma once
#include <iosfwd>
#include <string>
#include "board.hpp"

namespace sudoku {
	struct InputResult {
		bool valid;
		std::string message;
	};

	void printBoard(const sudoku::Board& board, std::ostream& output_stream);
	InputResult loadBoard(std::istream& input_stream, sudoku::Board& board);
}