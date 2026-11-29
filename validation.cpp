#include "validate.hpp"
#include <array>
#include <cstdint>

namespace sudoku {
	bool isValidInput(const sudoku::Board& board) {
		std::array<std::uint16_t, sudoku::BOARD_SIZE> row_mask = { 0 };
		std::array<std::uint16_t, sudoku::BOARD_SIZE> col_mask = { 0 };
		std::array<std::uint16_t, sudoku::BOARD_SIZE> box_mask = { 0 };
		for (int row = 0; row < sudoku::BOARD_SIZE; ++row) {
			for (int col = 0; col < sudoku::BOARD_SIZE; ++col) {
				std::uint8_t value = board.squares[sudoku::getIndex(row, col)];
				if (value == 0) continue;
				if (value > 9) return false;
				std::uint16_t bit = 1 << (value - 1);
				int box = sudoku::boxIndex(row, col);
				if ((row_mask[row] & bit) || (col_mask[col] & bit) || (box_mask[box] & bit)) {
					return false;
				}
				row_mask[row] |= bit;
				col_mask[col] |= bit;
				box_mask[box] |= bit;
			}
		}
		return true;
	}
	bool isValidSolution(const sudoku::Board& board) {
		std::array<std::uint16_t, sudoku::BOARD_SIZE> row_mask = { 0 };
		std::array<std::uint16_t, sudoku::BOARD_SIZE> col_mask = { 0 };
		std::array<std::uint16_t, sudoku::BOARD_SIZE> box_mask = { 0 };
		for (int row = 0; row < sudoku::BOARD_SIZE; ++row) {
			for (int col = 0; col < sudoku::BOARD_SIZE; ++col) {
				std::uint8_t value = board.squares[sudoku::getIndex(row, col)];
				if (value == 0 || value > 9) {
					return false;
				}
				std::uint16_t bit = 1 << (value - 1);
				int box = sudoku::boxIndex(row, col);
				if ((row_mask[row] & bit) || (col_mask[col] & bit) || (box_mask[box] & bit)) {
					return false;
				}
				row_mask[row] |= bit;
				col_mask[col] |= bit;
				box_mask[box] |= bit;
			}
		}
		std::uint16_t expected_mask = (1 << sudoku::BOARD_SIZE) - 1;
		for (int row = 0; row < sudoku::BOARD_SIZE; ++row) {
			if (row_mask[row] != expected_mask) {
				return false;
			}
		}
		return true;
	}


	bool inputUnchanged(const sudoku::Board& original, const sudoku::Board& solved) {
		for (int i = 0; i < sudoku::BOARD_CELLS; ++i) {
			if (original.squares[i] != 0 && original.squares[i] != solved.squares[i]) {
				return false;
			}
		}
		return true;
	}
}