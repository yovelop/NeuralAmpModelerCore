#include "nam_file.h"

#include <array>
#include <fstream>
#include <string>

namespace nam
{
nlohmann::json validate_nam_file(const std::filesystem::path& filename)
{
  const auto utf8 = filename.u8string();
  const std::string path(utf8.begin(), utf8.end());
  if (!std::filesystem::exists(filename))
    throw NamFileValidationError("Could not validate .nam file [" + path + "]: file does not exist.");

  std::ifstream input(filename);
  if (!input.is_open())
    throw NamFileValidationError("Could not validate .nam file [" + path + "]: file could not be read.");

  nlohmann::json config;
  try
  {
    input >> config;
  }
  catch (const nlohmann::json::parse_error& error)
  {
    throw NamFileValidationError("Could not parse .nam file [" + path + "]: " + error.what());
  }

  if (!config.is_object())
    throw NamFileValidationError("Invalid .nam file [" + path + "]: root JSON value must be an object.");

  constexpr std::array<const char*, 4> required_keys{"version", "architecture", "config", "weights"};
  for (const auto* key : required_keys)
  {
    if (config.find(key) == config.end())
      throw NamFileValidationError("Invalid .nam file [" + path + "]: missing required key \"" + key
                                   + "\".");
  }

  return config;
}
} // namespace nam
