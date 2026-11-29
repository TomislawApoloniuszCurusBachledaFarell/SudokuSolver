#include "cpu_solver.hpp"

CpuSolver::CpuSolver(const sudoku::Board& board) {
	state = buildState(board);
}

CpuSolver::SolverState CpuSolver::buildState(const sudoku::Board& board) {
	SolverState new_state{};
	new_state.board = board;
	for (int row = 0; row < sudoku::BOARD_SIZE; ++row) {
		for (int col = 0; col < sudoku::BOARD_SIZE; ++col) {
			std::uint8_t value = board.squares[sudoku::getIndex(row, col)];
			if (value != 0) {
				int box = sudoku::boxIndex(row, col);
				new_state.row_mask[row] |= (1 << (value - 1));
				new_state.col_mask[col] |= (1 << (value - 1));
				new_state.box_mask[box] |= (1 << (value - 1));
			}
		}
	}
	return new_state;
}

sudoku::Board CpuSolver::getBoard() const {
	return state.board;
}

sudoku::SolveResult CpuSolver::solve() {
	int best = -1;
	int best_count = 10;
	uint16_t best_available = 0;
	for (int row = 0; row < sudoku::BOARD_SIZE; ++row) {
		for (int col = 0; col < sudoku::BOARD_SIZE; ++col) {
			if (getBoard().squares[sudoku::getIndex(row, col)] != 0) continue;

			std::uint16_t used = state.row_mask[row] | state.col_mask[col] | state.box_mask[sudoku::boxIndex(row, col)];
			std::uint16_t available = ~used & 0x1FF;
			int count = sudoku::countBits(available);
			if (count == 0) {
				return sudoku::SolveResult::UNSOLVABLE;
			}
			if (count < best_count) {
				best_count = count;
				best = sudoku::getIndex(row, col);
				best_available = available;
				if (best_count == 1) {
					break;
				}
			}
		}
		if (best_count == 1) {
			break;
		}
	}

	if (best == -1) {
		return sudoku::SolveResult::SOLVED;
	}

	int best_row = sudoku::getRow(best);
	int best_col = sudoku::getCol(best);
	int best_box = sudoku::boxIndex(best_row, best_col);
	
	while (best_available != 0) {
		int value = sudoku::popLsb(best_available) + 1;
		state.board.squares[best] = static_cast<std::uint8_t>(value);
		state.row_mask[best_row] |= 1 << (value - 1);
		state.col_mask[best_col] |= 1 << (value - 1);
		state.box_mask[best_box] |= 1 << (value - 1);
		sudoku::SolveResult result = solve();
		if (result == sudoku::SolveResult::SOLVED) {
			return result;
		}
		state.board.squares[best] = 0;
		state.row_mask[best_row] &= ~(1 << (value - 1));
		state.col_mask[best_col] &= ~(1 << (value - 1));
		state.box_mask[best_box] &= ~(1 << (value - 1));
	}

	return sudoku::SolveResult::UNSOLVABLE;
}

