#pragma once

#include "board.hpp"

#include <array>
#include <cstdint>

namespace sudoku {
	constexpr int CELLS_PER_PACKED_WORD = 8;
	constexpr int PACKED_WORD_COUNT =
		(BOARD_CELLS + CELLS_PER_PACKED_WORD - 1) /
		CELLS_PER_PACKED_WORD;

	struct PackedBoard {
		std::array<std::uint32_t, PACKED_WORD_COUNT> words{};
	};

	constexpr std::uint8_t getPackedCell(
		const PackedBoard& board,
		int index) {
		const int word_index = index / CELLS_PER_PACKED_WORD;
		const int shift =
			(index % CELLS_PER_PACKED_WORD) * 4;
		return static_cast<std::uint8_t>(
			(board.words[word_index] >> shift) & 0xFu);
	}

	constexpr void setPackedCell(
		PackedBoard& board,
		int index,
		std::uint8_t value) {
		const int word_index = index / CELLS_PER_PACKED_WORD;
		const int shift =
			(index % CELLS_PER_PACKED_WORD) * 4;
		const std::uint32_t mask = 0xFu << shift;
		board.words[word_index] =
			(board.words[word_index] & ~mask) |
			((static_cast<std::uint32_t>(value) & 0xFu) << shift);
	}

	inline PackedBoard packBoard(const Board& board) {
		PackedBoard packed{};
		for (int index = 0; index < BOARD_CELLS; ++index) {
			setPackedCell(packed, index, board.squares[index]);
		}
		return packed;
	}

	inline Board unpackBoard(const PackedBoard& packed) {
		Board board{};
		for (int index = 0; index < BOARD_CELLS; ++index) {
			board.squares[index] = getPackedCell(packed, index);
		}
		return board;
	}
}
