#include "usage.hpp"
#include <sstream>
#include "options.hpp"
#include <iostream>

bool accepts(std::string flag, std::string input) {
  char* args[] = {flag.data(), input.data()};
  int i = 0;
  try {
    return cli::value(flag, i, 2, args) == input && i == 1;
  } catch (const std::invalid_argument& e) {
    if (std::string(e.what()).find(flag) == std::string::npos) throw;
    return false;
  }
}

int main() {
  std::ostringstream out;
  if (!cli::print_info("--version", 2, out) || out.str() != "aether-cli " AETHER_VERSION "\n")
    return 1;
  if (cli::print_info("--version", 3, out)) return 1;
  for (auto flag : {"--help", "-h", "help"}) {
    out.str("");
    if (!cli::print_info(flag, 2, out) || out.str().find("--port 8080") == std::string::npos ||
        out.str().find("--version") == std::string::npos) return 1;
  }
  char prompt[] = "--prompt";
  char* args[] = {prompt};
  int index = 0;
  try {
    cli::value(prompt, index, 1, args);
    return 1;
  } catch (const std::invalid_argument& error) {
    if (std::string_view(error.what()) != "Missing value for --prompt" || index != 0) return 1;
  }
  struct Case { const char* flag; const char* input; bool valid; };
  for (auto test : {
      Case{"--prompt", "--- summarize this", true}, {"--prompt", "--json", true},
      {"--model-id", "--example", true}, {"--tensor", "--name", true},
      {"--api-key", "--example", true}, {"--port", "--host", false},
      {"--port", "0", true}, {"--port", "65535", true}, {"--port", "65536", false},
      {"--port", "-1", false}, {"--port", "80x", false}, {"--host", "--port", false},
      {"--model", ".", true}, {"--model", "missing-directory/model.gguf", false},
      {"--device", "cpu", true}, {"--device", "bogus", false}, {"--scheduler", "oops", false},
      {"--ctx", "0", false}, {"--threads", "0", true}, {"--ctx", "2147483648", false},
      {"--ram-budget-mb", "17592186044416", false}, {"--temp", "nan", false},
      {"--top-p", "1.2", false}, {"--temp", "0.5", true}, {"--api-key", "", false}}) {
    if (accepts(test.flag, test.input) != test.valid) {
      std::cerr << test.flag << " " << test.input << "\n";
      return 1;
    }
  }
}
