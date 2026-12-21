//
// Created by peter on 2026-12-16.
//
#pragma once
#include "PluginAPI.h"
#include <filesystem>
#include <iostream>
#include <map>
#include <vector>
#include "ameas.h"

#if defined(_WIN32)
    #include <windows.h>
    using LibHandle = HMODULE;
#else
    #include <dlfcn.h>
    using LibHandle = void*;
#endif

#define PLUGINSFOLDER "./cmake-build-debug/plugins"
#define PLUGINSSUBFOLDER "plugins"

template <typename InterfaceT, typename BaseT, typename... Args>
class CentralFactory : public InterfaceT
{
public:
    using Creator = typename InterfaceT::Creator;
    void registerCreator(const std::string& id, Creator creator) override {
        creators_[id] = std::move(creator);
    }

    // Instantiate any registered function class by name
    BaseT* create(const std::string& id, Args... args) const {
        if (auto it = creators_.find(id); it != creators_.end()) {
            return it->second(std::forward<Args>(args)...).release();
        }
        return nullptr;
    }

    // List all registered IDs (useful for populating a GUI dropdown or menu)
    std::vector<std::string> availableFunctions() const {
        std::vector<std::string> keys;
        keys.reserve(creators_.size());
        for (const auto& [id, _] : creators_) {
            keys.push_back(id);
        }
        return keys;
    }

    void clear() { creators_.clear(); }

private:
    std::map<std::string, Creator> creators_;
};

class PluginManager {
public:
    CentralFactory<MeasFactory, meas, mrecords*> measFactory;
    CentralFactory<CritFactory, crit, mrecords*> critFactory;
    CentralFactory<TallyFactory, tally, mrecords*> tallyFactory;
    CentralFactory<SetFactory, set, mrecords*> setFactory;
    CentralFactory<TupleFactory, set, mrecords*> tupleFactory;
    CentralFactory<StringFactory, strmeas, mrecords*> stringFactory;
    CentralFactory<GraphFactory, gmeas, mrecords*> graphFactory;
    CentralFactory<UncastFactory, uncastmeas, mrecords*> uncastFactory;
    PameasContext ctx{measFactory,critFactory,tallyFactory,setFactory,
        tupleFactory,stringFactory,graphFactory,uncastFactory};

    void loadPluginsFromDir(const std::filesystem::path& dir) {
        if (!std::filesystem::exists(dir)) return;

        for (const auto& entry : std::filesystem::directory_iterator(dir)) {
            const auto ext = entry.path().extension();
            if (ext != ".dll" && ext != ".so" && ext != ".dylib") continue;

            LibHandle handle = nullptr;

            RegisterPluginFn initFn = nullptr;

#if defined(_WIN32)
            handle = LoadLibraryA(entry.path().string().c_str());
            if (handle) {
                initFn = reinterpret_cast<RegisterPluginFn>(GetProcAddress(handle, "register_plugin"));
            }
#else
            handle = dlopen(entry.path().c_str(), RTLD_NOW | RTLD_LOCAL);
            if (handle) {
                initFn = reinterpret_cast<RegisterPluginFn>(dlsym(handle, "register_plugin"));
            }
#endif
            if (handle && initFn) {
                initFn(ctx);
                handles_.push_back(handle);
            } else {
#if defined(_WIN32)
                DWORD errCode = GetLastError();
                if (!handle) {
                    std::cerr << "LoadLibraryA failed for " << entry.path() << " (error " << errCode << ")\n";
                    continue;
                }
                if (!initFn) {
                    std::cerr << "GetProcAddress failed for " << entry.path() << " (error " << errCode << ")\n";
                    FreeLibrary(handle);
                    continue;
                }
#else
                if (!handle) {
                    std::cerr << "dlopen failed for " << entry.path() << ": " << dlerror() << "\n";
                    continue;
                }
                if (const char* err = dlerror(); err != nullptr || !initFn) {
                    std::cerr << "dlsym failed for " << entry.path() << ": " << (err ? err : "null symbol") << "\n";
                    dlclose(handle);
                    continue;
                }
#endif
            }
        }
    }
    using RegisterFn = void (*) (PameasContext&);
    void registerLinkedLibrary(RegisterFn registerFn) {
        if (!registerFn) return;
        registerFn(ctx);
    }
    // Optional: combines names from all sub-factories into one vector
    std::vector<std::string> allAvailableFunctions() const {
        auto all = measFactory.availableFunctions();
        auto critNames = critFactory.availableFunctions();
        auto tallyNames = tallyFactory.availableFunctions();
        auto setNames = setFactory.availableFunctions();
        auto tupleNames = tupleFactory.availableFunctions();
        auto stringNames = stringFactory.availableFunctions();
        auto graphNames = graphFactory.availableFunctions();
        auto uncastNames = uncastFactory.availableFunctions();
        all.insert(all.end(), critNames.begin(), critNames.end());
        all.insert(all.end(), tallyNames.begin(), tallyNames.end());
        all.insert(all.end(), setNames.begin(), setNames.end());
        all.insert(all.end(), tupleNames.begin(), tupleNames.end());
        all.insert(all.end(), stringNames.begin(), stringNames.end());
        all.insert(all.end(), graphNames.begin(), graphNames.end());
        all.insert(all.end(), uncastNames.begin(), uncastNames.end());
        return all;
    }
    ~PluginManager()
    {
        measFactory.clear();
        critFactory.clear();
        tallyFactory.clear();
        setFactory.clear();
        tupleFactory.clear();
        stringFactory.clear();
        graphFactory.clear();
        uncastFactory.clear();
        for (LibHandle h : handles_) {
#if defined(_WIN32)
            FreeLibrary(h);
#else
            dlclose(h);
#endif
        }
    }

private:
    std::vector<LibHandle> handles_;
};

