#pragma once
#include <string>
#include <cstdint>
#include <iostream>
#include <filesystem>
#include "board.hpp"

namespace sudoku {
	struct InputResult {
		bool valid;
		std::string message;
	};

	void printBoard(const sudoku::Board& board, std::filesystem::path output_file);
	void printBoard(const sudoku::Board& board, std::ostream& output_stream);
	InputResult loadBoard(const std::filesystem::path& filename, sudoku::Board& board);
}