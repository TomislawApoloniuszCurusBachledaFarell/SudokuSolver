#include <chrono>
#include <string>
#include <filesystem> 
#include <iostream>

#include "cpu_solver.hpp"
#include "gpu_solver.hpp"
#include "io.hpp"
#include "validate.hpp"
#include "board.hpp"

namespace {
	enum class SolverMode {
		CPU,
		GPU,
		COMPARE
	};

	void printUsage() {
		std::cout
			<< "Usage: SudokuSolver [--cpu|--gpu|--compare] "
			<< "input_file [output_file]\n";
	}

	bool isCorrectSolution(
		const sudoku::Board& input,
		const sudoku::Board& solution) {
		return sudoku::inputUnchanged(input, solution) &&
			sudoku::isValidSolution(solution);
	}
}

sudoku::SolveResult runCpu(
	const sudoku::Board& input_board,
	sudoku::Board& solution,
	double& cpu_time) {
	CpuSolver solver(input_board);
	const auto start_time = std::chrono::steady_clock::now();
	const sudoku::SolveResult solve_result = solver.solve();
	const auto end_time = std::chrono::steady_clock::now();
	cpu_time = std::chrono::duration<double, std::milli>(
		end_time - start_time).count();
	if (solve_result == sudoku::SolveResult::SOLVED) {
		solution = solver.getBoard();
	}
	return solve_result;
}

sudoku::SolveResult runGpu(
	const sudoku::Board& input_board,
	sudoku::Board& solution,
	double& gpu_time,
	GpuStats& gpu_stats,
	std::string& gpu_error) {
	GpuSolver solver;
	const auto start_time = std::chrono::steady_clock::now();
	const sudoku::SolveResult solve_result = solver.solve(input_board);
	const auto end_time = std::chrono::steady_clock::now();
	gpu_time = std::chrono::duration<double, std::milli>(
		end_time - start_time).count();
	gpu_stats = solver.getStats();
	gpu_error = solver.getErrorMessage();
	if (solve_result == sudoku::SolveResult::SOLVED) {
		solution = solver.getBoard();
	}
	return solve_result;
}



int main(int argc, char* argv[]) {
	SolverMode mode = SolverMode::CPU;
	int argument_index = 1;

	if (argc > 1) {
		const std::string option = argv[1];
		if (option == "--cpu") {
			mode = SolverMode::CPU;
			++argument_index;
		}
		else if (option == "--gpu") {
			mode = SolverMode::GPU;
			++argument_index;
		}
		else if (option == "--compare") {
			mode = SolverMode::COMPARE;
			++argument_index;
		}
		else if (option == "--help") {
			printUsage();
			return 0;
		}
	}

	const int remaining_arguments = argc - argument_index;
	if (remaining_arguments < 1 || remaining_arguments > 2) {
		printUsage();
		return 1;
	}

	const std::filesystem::path input_file = argv[argument_index];
	std::filesystem::path output_file;
	const bool has_output_file = remaining_arguments == 2;
	if (has_output_file) {
		output_file = argv[argument_index + 1];
	}

	sudoku::Board input_board{};
	const sudoku::InputResult result =
		sudoku::loadBoard(input_file, input_board);
	if (!result.valid) {
		std::cerr << "Error loading board: " << result.message << std::endl;
		return 1;
	}

	if (!sudoku::isValidInput(input_board)) {
		std::cerr << "Invalid input board." << std::endl;
		return 1;
	}

	sudoku::Board cpu_solution{};
	sudoku::Board gpu_solution{};
	double cpu_time = 0.0;
	double gpu_time = 0.0;
	GpuStats gpu_stats{};
	std::string gpu_error;


	sudoku::SolveResult solve_result = sudoku::SolveResult::ERROR;
	sudoku::Board solved_board{};

	if (mode == SolverMode::CPU) {
		solve_result = runCpu(input_board, cpu_solution, cpu_time);
		std::cout << "CPU: " << cpu_time << " ms\n";
		solved_board = cpu_solution;
	}
	else if (mode == SolverMode::GPU) {
		solve_result = runGpu(
			input_board,
			gpu_solution,
			gpu_time,
			gpu_stats,
			gpu_error);
		std::cout << "GPU: " << gpu_time << " ms\n";
		std::cout
			<< "GPU device: " << gpu_stats.device_time_ms << " ms"
			<< ", BFS iterations: " << gpu_stats.bfs_iterations
			<< ", warp iterations: " << gpu_stats.warp_iterations
			<< ", thread iterations: " << gpu_stats.thread_iterations
			<< ", DFS launches: " << gpu_stats.dfs_launches
			<< ", DFS steps: " << gpu_stats.dfs_steps
			<< ", expanded states: " << gpu_stats.expanded_states
			<< ", peak frontier: " << gpu_stats.peak_frontier
			<< ", capacity: " << gpu_stats.capacity
			<< ", GPU DFS: "
			<< (gpu_stats.used_gpu_dfs ? "yes" : "no")
			<< '\n';
		solved_board = gpu_solution;
	}
	else {
		const sudoku::SolveResult cpu_result =
			runCpu(input_board, cpu_solution, cpu_time);
		const sudoku::SolveResult gpu_result =
			runGpu(
				input_board,
				gpu_solution,
				gpu_time,
				gpu_stats,
				gpu_error);
		std::cout << "CPU: " << cpu_time << " ms\n";
		std::cout << "GPU: " << gpu_time << " ms\n";
		std::cout
			<< "GPU device: " << gpu_stats.device_time_ms << " ms"
			<< ", BFS iterations: " << gpu_stats.bfs_iterations
			<< ", warp iterations: " << gpu_stats.warp_iterations
			<< ", thread iterations: " << gpu_stats.thread_iterations
			<< ", DFS launches: " << gpu_stats.dfs_launches
			<< ", DFS steps: " << gpu_stats.dfs_steps
			<< ", expanded states: " << gpu_stats.expanded_states
			<< ", peak frontier: " << gpu_stats.peak_frontier
			<< ", capacity: " << gpu_stats.capacity
			<< ", GPU DFS: "
			<< (gpu_stats.used_gpu_dfs ? "yes" : "no")
			<< '\n';

		if (cpu_result != gpu_result) {
			std::cerr << "CPU and GPU returned different statuses.\n";
			return 1;
		}
		if (cpu_result == sudoku::SolveResult::SOLVED &&
			(!isCorrectSolution(input_board, cpu_solution) ||
			 !isCorrectSolution(input_board, gpu_solution))) {
			std::cerr << "CPU or GPU returned an invalid solution.\n";
			return 1;
		}

		solve_result = gpu_result;
		solved_board = gpu_solution;
	}

	if (solve_result == sudoku::SolveResult::ERROR) {
		if (!gpu_error.empty()) {
			std::cerr << "GPU error: " << gpu_error << '\n';
		}
		else {
			std::cerr << "Solver error.\n";
		}
		return 1;
	}
	if (solve_result == sudoku::SolveResult::INVALID_INPUT) {
		std::cerr << "Invalid input board.\n";
		return 1;
	}
	if (solve_result == sudoku::SolveResult::UNSOLVABLE) {
		std::cerr << "The Sudoku puzzle is unsolvable." << std::endl;
		return 1;
	}

	if (!isCorrectSolution(input_board, solved_board)) {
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

