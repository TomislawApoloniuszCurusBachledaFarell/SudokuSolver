#include <chrono>
#include "cpu_solver.hpp"
#include "io.hpp"
#include "validate.hpp"
#include "board.hpp"

int main(int argc, char* argv[]) {
	if (argc < 2 || argc > 3) {
		std::cout << "Usage: SudokuSolver input_file outpu_file(optional, console output as default)\n";
		return 1;
	}
	std::filesystem::path input_file = argv[1];
	std::filesystem::path output_file;
	bool has_output_file = (argc == 3);
	if (has_output_file) {
		output_file = argv[2];
	}

	sudoku::Board sudoku_board;
	sudoku::InputResult result = loadBoard(input_file, sudoku_board);
	if (!result.valid) {
		std::cerr << "Error loading board: " << result.message << std::endl;
		return 1;
	}

	if (!sudoku::isValidInput(sudoku_board)) {
		std::cerr << "Invalid input board." << std::endl;
		return 1;
	}

	sudoku::Board input_board = sudoku_board;
	CpuSolver solver(sudoku_board);
	auto start_time = std::chrono::high_resolution_clock::now();
	if (solver.solve() != sudoku::SolveResult::SOLVED) {
		std::cerr << "The Sudoku puzzle is unsolvable." << std::endl;
		return 1;
	}
	auto end_time = std::chrono::high_resolution_clock::now();
	auto duration = std::chrono::duration<double, std::milli>(end_time - start_time);

	// Print the time taken to solve the puzzle on cpu;
	std::cout << "CPU: " << duration << std::endl;
	sudoku::Board solved_board = solver.getBoard();

	if (!sudoku::inputUnchanged(input_board, solved_board)) {
		std::cerr << "The solution changed the original input." << std::endl;
		return 1;
	}

	if (!sudoku::isValidSolution(solved_board)) {
		std::cerr << "The solution is not valid." << std::endl;
		return 1;
	}

	if (has_output_file) {
		sudoku::printBoard(solved_board, output_file);
	}
	else {
		sudoku::printBoard(solved_board, std::cout);
	}
	return 0;
}