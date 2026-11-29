#pragma once
#include <cstdint>
#include <array>
#include <bit>

namespace sudoku {
	constexpr int BOARD_SIZE = 9;
	constexpr int BOARD_CELLS = 81;

	struct Board
	{
		std::array<std::uint8_t, BOARD_CELLS> squares{};
	};

	constexpr int getIndex(int row, int col) {
		return row * BOARD_SIZE + col;
	}

	constexpr int getRow(int index) {
		return index / BOARD_SIZE;
	}

	constexpr int getCol(int index) {
		return index % BOARD_SIZE;
	}

	constexpr int boxIndex(int row, int column) {
		return (row / 3) * 3 + column / 3;
	}

	inline int popLsb(std::uint16_t& bb) {
		int possible_nb = std::countr_zero(bb);
		bb &= bb - 1;
		return possible_nb;
	}


	constexpr int countBits(std::uint16_t value) {
		return std::popcount(value);
	}
}


