//
// Created by peter on 2026-12-20.
//

#ifndef FLAGCALC_CONFIG_H
#define FLAGCALC_CONFIG_H
#pragma once
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <nlohmann/json.hpp>


inline void trim(std::string& str) {
    // Find the first non-whitespace character from the beginning
    auto first = std::find_if_not(str.begin(), str.end(), ::isspace);
    str.erase(str.begin(), first); // Erase leading whitespace

    // Find the first non-whitespace character from the end (use rbegin/rend)
    auto last = std::find_if_not(str.rbegin(), str.rend(), ::isspace);
    str.erase(last.base(), str.end()); // Erase trailing whitespace
}

namespace fs = std::filesystem;

inline fs::path ensure_path(const fs::path& file_path, const fs::path& default_dir) {
    // Check if the path has a parent/directory component
    if (!file_path.has_relative_path() || file_path.filename() == file_path) {
        // If it's just a filename, combine it with the default directory
        return default_dir / file_path;
    }
    // Otherwise, return the original path
    return file_path;
}

inline fs::path resolvePath(const fs::path& basePath, const fs::path& secondPath) {
    if (secondPath.empty()) {
        return basePath;
    }
    if (secondPath.is_absolute()) {
        return secondPath;
    }
    return basePath / secondPath;
}

// Cross-platform helper to get the user's home directory
inline fs::path getHomeDir() {
#ifdef _WIN32
    if (const char* userProfile = std::getenv("USERPROFILE")) {
        return fs::path(userProfile);
    }
    const char* homeDrive = std::getenv("HOMEDRIVE");
    const char* homePath  = std::getenv("HOMEPATH");
    if (homeDrive && homePath) {
        return fs::path(std::string(homeDrive) + homePath);
    }
#else
    if (const char* home = std::getenv("HOME")) {
        return fs::path(home);
    }
#endif
    return fs::path(); // Fallback if environment variables are unset
}

// Expands a leading '~' in a std::filesystem::path
inline fs::path expandTilde(const fs::path& p) {
    std::string str = p.string();

    if (str == "~") {
        return getHomeDir();
    }

    if (str.size() >= 2 && str[0] == '~' && (str[1] == '/' || str[1] == '\\')) {
        fs::path home = getHomeDir();
        if (!home.empty()) {
            // str.substr(2) skips "~/" or "~\", preventing '/' from treating it as a root path
            return (home / str.substr(2)).make_preferred();
        }
    }

    return p;
}

void inline ensureDefaultConfig(const std::filesystem::path& configPath) {
    if (std::filesystem::exists(configPath)) {
        return; // Already exists, keep user's settings
    }

    nlohmann::json defaultConfig = nlohmann::json::object({
        {"dirs", nlohmann::json::object({
            {"home_dir", "~/flagcalc"},
            {"plugins_dir", "bin/plugins"},
            {"bin_dir", "bin"},
            {"testgraph_dir", "testgraph"},
            {"graphout_dir", "graphout"},
            {"python_dir", "python"},
            {"scripts_dir", "scripts"},
            {"storedprocedures_dir", "storedprocedures"},
            {"workspace_dir", "workspace"},
            {"verbosity_dir", "verbosity"}
        })},
        {"max_threads", -1},
        {"flagcalc_exe_name","flagcalc"},
        {"plugin_paths", nlohmann::json::array({})}
    });
    std::ofstream out(configPath);
    out << defaultConfig.dump(4) << '\n'; // Pretty-print with 4-space indent
}

namespace fs = std::filesystem;

inline fs::path getConfigFilePath(const std::string& appName, const std::string& fileName) {
    fs::path baseDir;
#ifdef DEV_CONFIG_DIR
    // Development (Debug build): use project directory
    fs::path devDir(DEV_CONFIG_DIR);
    fs::create_directories(devDir);
    return devDir / fileName;
#else
#if defined(_WIN32)
    // Windows: %APPDATA% -> C:\Users\<User>\AppData\Roaming
    if (const char* appData = std::getenv("APPDATA")) {
        baseDir = appData;
    } else if (const char* userProfile = std::getenv("USERPROFILE")) {
        baseDir = fs::path(userProfile) / "AppData" / "Roaming";
    } else {
        throw std::runtime_error("Could not determine Windows AppData directory.");
    }

#elif defined(__APPLE__)
    // macOS: ~/Library/Application Support
    if (const char* home = std::getenv("HOME")) {
        baseDir = fs::path(home) / "Library" / "Application Support";
    } else {
        throw std::runtime_error("Could not determine macOS HOME directory.");
    }

#else
    // Linux / Unix: $XDG_CONFIG_HOME or fallback to ~/.config
    if (const char* xdgConfig = std::getenv("XDG_CONFIG_HOME")) {
        baseDir = xdgConfig;
    } else if (const char* home = std::getenv("HOME")) {
        baseDir = fs::path(home) / ".config";
    } else {
        throw std::runtime_error("Could not determine Linux config directory.");
    }
#endif

#endif

    fs::path appConfigDir = baseDir / appName;
    fs::create_directories(appConfigDir); // Creates folders if they don't exist yet


    return appConfigDir / fileName;
}

using json = nlohmann::json;
namespace fs = std::filesystem;

struct configDirs
{
    std::string home_dir;
    std::string plugins_dir;
    std::string bin_dir;
    std::string testgraph_dir;
    std::string graphout_dir;
    std::string python_dir;
    std::string scripts_dir;
    std::string storedprocedures_dir;
    std::string workspace_dir;
    std::string verbosity_dir;
};

struct ConfigMap
{
    configDirs dirs;
    std::vector<std::string> plugin_paths {};
    // std::map<std::string, std::string> dirs {};
    std::string exeName {};
    int maxThreads = std::thread::hardware_concurrency();
};

inline ConfigMap loadConfig(const fs::path& configPath) {
    if (!fs::exists(configPath)) {
        throw std::runtime_error("Config file not found: " + configPath.string());
    }

    std::ifstream file(configPath);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open config file.");
    }

    // Parse the file into a json object
    json config = json::parse(file, nullptr, false);

    ConfigMap configMap;
    if (config.is_object()) {
        try
        {
            configMap.maxThreads = config.value("max_threads", -1);
        }
        catch (const json::type_error& e) {
            std::cerr << "JSON Type Error (ID " << e.id << "): " << e.what() << '\n';
        }
        catch (const json::exception& e) {
            // Optional: catches all other nlohmann::json errors (parse_error, out_of_range, etc.)
            std::cerr << "Other JSON Error: " << e.what() << '\n';
        }
    } else
    {
        // File was an array, null, or invalid JSON: use defaults (and optionally overwrite the bad file)
        configMap.maxThreads = -1;    }
    if (configMap.maxThreads < 0)
    {
        configMap.maxThreads = std::thread::hardware_concurrency(); // greedy
    }

#if defined(_WIN32)
    if (config.is_object()) {
        try
        {
            configMap.exeName = config.value("flagcalc_exe_name", "flagcalc.exe");
        }
        catch (const json::type_error& e) {
            std::cerr << "JSON Type Error (ID " << e.id << "): " << e.what() << '\n';
        }
        catch (const json::exception& e) {
            // Optional: catches all other nlohmann::json errors (parse_error, out_of_range, etc.)
            std::cerr << "Other JSON Error: " << e.what() << '\n';
        }

    } else
    {
        // File was an array, null, or invalid JSON: use defaults (and optionally overwrite the bad file)
        configMap.exeName = "flagcalc.exe";
    }
#else
    if (config.is_object()) {
        try
        {
            configMap.exeName = config.value("flagcalc_exe_name", "flagcalc");
        }
    catch (const json::type_error& e) {
        std::cerr << "JSON Type Error (ID " << e.id << "): " << e.what() << '\n';
    }
    catch (const json::exception& e) {
        // Optional: catches all other nlohmann::json errors (parse_error, out_of_range, etc.)
        std::cerr << "Other JSON Error: " << e.what() << '\n';
    }

    } else
    {
        // File was an array, null, or invalid JSON: use defaults (and optionally overwrite the bad file)
        configMap.exeName = "flagcalc";
    }
#endif

    // 2. Iterate through all key-value pairs in the "paths" object
    if (config.contains("dirs") && config["dirs"].is_object())
    {
        configMap.dirs.home_dir = ".";
        for (const auto& [key, val] : config["dirs"].items())
        {
            if (key == "home_dir")
            {
                configMap.dirs.home_dir = expandTilde(val).string();
                break;
            }
        }
    }

    if (config.contains("dirs") && config["dirs"].is_object()) {
        for (const auto& [key, val2] : config["dirs"].items()) {
            std::string val = expandTilde(val2).string();
            if (key == "plugins_dir")
                configMap.dirs.plugins_dir = resolvePath(configMap.dirs.home_dir,val).string();
            else if (key == "bin_dir")
                configMap.dirs.bin_dir = resolvePath(configMap.dirs.home_dir,val).string();
            else if (key == "testgraph_dir")
                configMap.dirs.testgraph_dir = resolvePath(configMap.dirs.home_dir,val).string();
            else if (key == "graphout_dir")
                configMap.dirs.graphout_dir = resolvePath(configMap.dirs.home_dir,val).string();
            else if (key == "python_dir")
                configMap.dirs.python_dir = resolvePath(configMap.dirs.home_dir,val).string();
            else if (key == "scripts_dir")
                configMap.dirs.scripts_dir = resolvePath(configMap.dirs.home_dir,val).string();
            else if (key == "storedprocedures_dir")
                configMap.dirs.storedprocedures_dir = resolvePath(configMap.dirs.home_dir,val).string();
            else if (key == "verbosity_dir")
                configMap.dirs.verbosity_dir = resolvePath(configMap.dirs.home_dir,val).string();
            else if (key == "workspace_dir")
                configMap.dirs.workspace_dir = resolvePath(configMap.dirs.home_dir,val).string();
        }
    }


    // 1. Check that the top-level JSON is an object, contains the key, and that it is an array
    configMap.plugin_paths.clear();
    if (config.is_object() && config.contains("plugin_paths") && config["plugin_paths"].is_array()) {
        for (const auto& item : config["plugin_paths"]) {
            // 2. Ensure each element inside the array is actually a string before extracting
            if (item.is_string()) {
                fs::path dir = configMap.dirs.home_dir;
                fs::path file = expandTilde(item.get<std::string>());
                fs::path path = resolvePath(dir,file).string();
                configMap.plugin_paths.push_back(path.string());
            }
        }
    }

    return configMap;
}


#endif //FLAGCALC_CONFIG_H