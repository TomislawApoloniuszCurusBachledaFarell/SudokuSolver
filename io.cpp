#include "io.hpp"
#include <filesystem>
#include <fstream>

namespace sudoku {
	// z za³o¿enia tablica wejœciowa jest poprawnie wype³niona, wiêc nie sprawdzamy poprawnoœci danych wejœciowych
	void printBoard(const sudoku::Board& board, std::ostream& output_stream) {
		for (int row = 0; row < sudoku::BOARD_SIZE; ++row) {
			for (int col = 0; col < sudoku::BOARD_SIZE; ++col) {
			std::uint8_t value = board.squares[sudoku::getIndex(row, col)];
				if (value == 0) {
					output_stream << ". ";
				}
				else {
					output_stream << static_cast<int>(value) << " ";
				}
			}
			output_stream << std::endl;
		}
	}


	void printBoard(const sudoku::Board& board, std::filesystem::path output_file) {
		std::ofstream file(output_file);
		if (!file.is_open()) {
			std::cerr << "Could not open output file: " << output_file << std::endl;
			return;
		}
		printBoard(board, file);
		file.close();
	}

	InputResult loadBoard(const std::filesystem::path& filename, sudoku::Board& board) {
		std::ifstream file(filename);
		if (!file.is_open()) {
			return { false, "Could not open file: " + filename.string() };
		}

		auto fail = [&file](const std::string& message) {
			file.close();
			return InputResult{ false, message };
		};

		sudoku::Board temp_board = {};
		std::string line;
		int row = 0;
		while (std::getline(file, line)) {
			if (line.empty()) continue;
			if (row >= sudoku::BOARD_SIZE) {
				return fail("Too many rows in the input file.");
			}
			int col = 0;
			for (char ch : line) {
				if (ch == ' ' || ch == '\t' || ch == '\r') continue;
				if (col >= sudoku::BOARD_SIZE) {
					return fail("Too many columns in row " + std::to_string(row + 1));
				}
				if (ch == '.' || ch == '0') {
					temp_board.squares[sudoku::getIndex(row, col)] = 0;
				}
				else if (ch >= '1' && ch <= '9') {
					temp_board.squares[sudoku::getIndex(row, col)] =
						static_cast<std::uint8_t>(ch - '0');
				}
				else {
					return fail("Invalid character '" + std::string(1, ch) + "' in row " + std::to_string(row + 1));
				}
				col++;
			}
			if (col != sudoku::BOARD_SIZE) {
				return fail("Not enough columns in row " + std::to_string(row + 1));
			}
			row++;
		}
		if (row != sudoku::BOARD_SIZE) {
			return fail("Not enough rows in the input file.");
		}
		board = temp_board;
		file.close();
		return { true, "" };
	}
}