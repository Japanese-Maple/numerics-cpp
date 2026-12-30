#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>

#include <map>
#include <list>
#include <functional>

#include <iostream>
#include <fstream>
#include <string>
#include <format>

//--------------------------------------------------------------------------------------------------------------------------
template <typename T>
struct Matrix {
    std::vector<T> data;
    int rows;
    int cols;
};

template <typename T>
std::vector<T> EmptyArray(int rows, int cols) {
    std::vector<T> v(rows * cols);
    return v;
}

template <typename T, typename F>
void FillMatrix(Matrix<T>& mat, F func) {
    for (int i = 0; i < mat.rows; ++i) {
        for (int j = 0; j < mat.cols; ++j) {
            mat.data[i * mat.cols + j] = func(i, j);
        }
    }
}

// i -> j -> k
// A^(ar x ac) @ B^(br x bc) = C^(ar x bc) ==> ac = br
template <typename T>  
std::vector<T> MatrixMultiplication_ijk(const std::vector<T>& A_mat, int a_r, int a_c, const std::vector<T>& B_mat, int b_r, int b_c) {
    if (a_c == b_r) {
        std::vector<T> C_mat(a_r * b_c);

        for (int i = 0; i < a_r; ++i) {
            for (int j = 0; j < b_c; ++j) {
                T dot_product = 0;
                for (int k = 0; k < a_c; ++k) {
                    dot_product += A_mat[i * a_c + k] * B_mat[k * b_c + j];
                }

                C_mat[i * b_c + j] = dot_product;
            }
        }

        return C_mat;
    }
    
    std::cerr << "dim mismatch, could not multiply the matrices" << "\n";
    return {};
}

// i -> k -> j
// A^(ar x ac) @ B^(br x bc) = C^(ar x bc) ==> ac = br
template <typename T>  
Matrix<T> MatrixMultiplication_ikj(const Matrix<T>& A_mat, const Matrix<T>& B_mat) {
    if (A_mat.cols == B_mat.rows) {
        Matrix<T> C_mat{EmptyArray<T>(A_mat.rows, B_mat.cols), A_mat.rows, B_mat.cols};

        for (int i = 0; i < A_mat.rows; ++i) {
            for (int k = 0; k < A_mat.cols; ++k) {
                for (int j = 0; j < B_mat.cols; ++j) {
                    C_mat.data[i * C_mat.cols + j] += A_mat.data[i * A_mat.cols + k] * B_mat.data[k * B_mat.cols + j];
                }
            }
        }

        return C_mat;
    }
    
    std::cerr << "dim mismatch, could not multiply the matrices" << "\n";
    return {};
}

template <typename T>
void PrintMatrix(const Matrix<T>& mat, int precision) {
    T max_elem = *std::max_element(mat.data.begin(), mat.data.end());
    int width  = std::to_string(static_cast<int>(max_elem)).size() + precision + 2;

    for (int i = 0; i < mat.rows; ++i) {
        for (int j = 0; j < mat.cols; ++j) {
            std::cout << std::format("{:>{}.{}f}", mat.data[i * mat.cols + j], width, precision);
        }
        std::cout << "\n";
    }
    std::cout << "\n";
}

template <typename T>
void SaveCSV(const Matrix<T>& mat, const std::string& path) {
    std::ofstream file(path);
    for (int i = 0; i < mat.rows; ++i) {
        for (int j = 0; j < mat.cols; ++j) {
            file << std::format("{:.17g}", mat.data[i * mat.cols + j]);
            if (j < mat.cols - 1) file << ", ";
        }
        file << "\n";
    }
}

//--------------------------------------------------------------------------------------------------------------------------

int main() {
    std::cout << "Matrix Multiplication:" << "\n\n";

    int n_a = 16, m_a = 8;
    Matrix<double> A{EmptyArray<double>(n_a, m_a), n_a, m_a};

    int n_b = 8, m_b = 16;
    Matrix<double> B{EmptyArray<double>(n_b, m_b), n_b, m_b};

    std::map<std::string, std::function<double(int, int)>> patterns = {
        {"Hilbert", [](int i, int j) { return 1.0 / (i + j + 1); }},
        // {"", [](int i, int j) {return static_cast<double>(i ^ j);}},
        {"Euclid's orchard", [](int i, int j) {return (std::gcd(i + 1, j + 1) == 1) ? 1.0 : 0.0;}},
        {"Sierpinski triangle", [](int i, int j) {return ((i & j) == 0) ? 1.0 : 0.0;}}
    };

    FillMatrix(A, patterns.at("Hilbert"));
    FillMatrix(B, patterns.at("Hilbert"));

    auto C = MatrixMultiplication_ikj<double>(A, B);

    SaveCSV(A, "data/A_mat.csv");
    SaveCSV(B, "data/B_mat.csv");
    SaveCSV(C, "data/C_mat.csv");


    if (A.rows <= 16 && A.cols <= 16) {

        int precision  = 3;

        PrintMatrix(A, precision);
        PrintMatrix(B, precision);
        PrintMatrix(C, precision);
    }

    std::size_t bytes = sizeof(double) * A.rows * A.cols;
    std::cout << std::format("Matrix A size: {:.2f} KB\n", bytes / 1024.0);

    return 0;
}