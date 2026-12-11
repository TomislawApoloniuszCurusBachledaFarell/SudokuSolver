#include "io.hpp"
#include <istream>
#include <ostream>

namespace sudoku {
	void printBoard(const sudoku::Board& board, std::ostream& output_stream) {
		char line[sudoku::BOARD_CELLS + 2];
		for (int index = 0; index < sudoku::BOARD_CELLS; ++index) {
			line[index] = static_cast<char>('0' + board.squares[index]);
		}
		line[sudoku::BOARD_CELLS] = '\r';
		line[sudoku::BOARD_CELLS + 1] = '\n';
		output_stream.write(line, sizeof(line));
	}

	InputResult loadBoard(std::istream& input_stream, sudoku::Board& board) {
		std::string line;
		if (!std::getline(input_stream, line)) {
			return { false, input_stream.eof() && !input_stream.bad()
				? "Not enough boards in the input file for the requested count."
				: "Could not read the input file." };
		}
		if (!input_stream.eof() && !line.empty() && line.back() == '\r') {
			line.pop_back();
		}
		if (line.size() != sudoku::BOARD_CELLS) {
			return { false, "Expected exactly 81 digits." };
		}

		sudoku::Board temp_board{};
		for (int index = 0; index < sudoku::BOARD_CELLS; ++index) {
			const char digit = line[index];
			if (digit < '0' || digit > '9') {
				return { false, "Only digits 0 through 9 are allowed." };
			}
			temp_board.squares[index] = static_cast<std::uint8_t>(digit - '0');
		}
		board = temp_board;
		return { true, {} };
	}
}