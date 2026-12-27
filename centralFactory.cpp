//
// Created by peter on 2026-12-16.
//
#pragma once
#include "measures/PluginAPI.h"
#include <filesystem>
#include <iostream>
#include <map>
#include <vector>
#include "evaluate/eval_records.h"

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
    std::map<std::string, Creator> creators_ {};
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
    // PameasContext ctx{measFactory,critFactory,tallyFactory,setFactory,
        // tupleFactory,stringFactory,graphFactory,uncastFactory};
    FactoryMap factories {
        {measuretype::mtbool, &critFactory},
        {measuretype::mtdiscrete, &tallyFactory},
        {measuretype::mtcontinuous, &measFactory},
        {measuretype::mtset, &setFactory},
        {measuretype::mttuple, &tupleFactory},
        {measuretype::mtgraph, &graphFactory},
        {measuretype::mtuncast,&uncastFactory},
        {measuretype::mtstring,&stringFactory}
    };

    PluginManager() = default;
    PluginManager(const PluginManager&) = delete;
    PluginManager& operator=(const PluginManager&) = delete;
    PluginManager(PluginManager&&) = delete;
    PluginManager& operator=(PluginManager&&) = delete;

    void loadPluginsFromFile(const std::filesystem::path& entry) {
        LibHandle handle = nullptr;
        RegisterPluginFn initFn = nullptr;
#if defined(_WIN32)
        handle = LoadLibraryA(entry.string().c_str());
        if (handle) {
            initFn = reinterpret_cast<RegisterPluginFn>(GetProcAddress(handle, "register_plugin"));
        }
#else
        handle = dlopen(entry.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (handle) {
            initFn = reinterpret_cast<RegisterPluginFn>(dlsym(handle, "register_plugin"));
        }
#endif
        if (handle && initFn) {
            initFn(factories);
            handles_.push_back(handle);
        } else {
#if defined(_WIN32)
            DWORD errCode = GetLastError();
            if (!handle) {
                std::cerr << "LoadLibraryA failed for " << entry << " (error " << errCode << ")\n";
                return;
            }
            if (!initFn) {
                std::cerr << "GetProcAddress failed for " << entry << " (error " << errCode << ")\n";
                FreeLibrary(handle);
                return;
            }
#else
            if (!handle) {
                std::cerr << "dlopen failed for " << entry << ": " << dlerror() << "\n";
                return;
            }
            if (const char* err = dlerror(); err != nullptr || !initFn) {
                std::cerr << "dlsym failed for " << entry << ": " << (err ? err : "null symbol") << "\n";
                dlclose(handle);
                return;
            }
#endif
        }
    }
    void loadPluginsFromDir(const std::filesystem::path& dir)
    {
        if (!std::filesystem::exists(dir)) return;

        for (const auto& entry : std::filesystem::directory_iterator(dir))
        {
            const auto ext = entry.path().extension();
            if (ext != ".dll" && ext != ".so" && ext != ".dylib") continue;
            loadPluginsFromFile(entry.path());
        }
    }
    using RegisterFn = void (*) (PameasContext&);
    // void registerLinkedLibrary(RegisterFn registerFn) {
        // if (!registerFn) return;
        // registerFn(ctx);
    // }
    // Optional: combines names from all sub-factories into one vector
    std::vector<std::pair<std::string,measuretype>> allAvailableFunctions() const {
        auto measNames = measFactory.availableFunctions();
        auto critNames = critFactory.availableFunctions();
        auto tallyNames = tallyFactory.availableFunctions();
        auto setNames = setFactory.availableFunctions();
        auto tupleNames = tupleFactory.availableFunctions();
        auto stringNames = stringFactory.availableFunctions();
        auto graphNames = graphFactory.availableFunctions();
        auto uncastNames = uncastFactory.availableFunctions();
        std::vector<std::pair<std::string,measuretype>> out {};
        for (auto f : measNames)
            out.emplace_back(f,mtcontinuous);
        for (auto f : critNames)
            out.emplace_back(f,mtbool);
        for (auto f : tallyNames)
            out.emplace_back(f,mtdiscrete);
        for (auto s : setNames)
            out.emplace_back(s,mtset);
        for (auto f : tupleNames)
            out.emplace_back(f,mttuple);
        for (auto s : stringNames)
            out.emplace_back(s,mtstring);
        for (auto s : graphNames)
            out.emplace_back(s,mtgraph);
        for (auto s : uncastNames)
            out.emplace_back(s,mtuncast);
        return out;
    }
    ~PluginManager()
    {
        // std::cerr << "PluginManager dtor: " << this << "\n";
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
    std::vector<LibHandle> handles_ {};
};

