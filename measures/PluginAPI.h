//
// Created by peter on 2026-12-16.
//

#ifndef FCLIB_PLUGINAPI_H
#define FCLIB_PLUGINAPI_H

#pragma once
#include <functional>
#include <memory>
#include <string>
#include "meas.h"
#include <type_traits>


#if defined(_WIN32)
    #define PLUGIN_EXPORT extern "C" __declspec(dllexport)
#else
    #define PLUGIN_EXPORT extern "C" __attribute__((visibility("default")))
#endif


template <typename... Args>
class AbstractFactory {
public:
    using Creator = std::function<std::unique_ptr<AbstractMeas>(Args...)>;
    virtual ~AbstractFactory() = default;
    virtual AbstractMeas* create(const std::string& id, Args... args) const = 0;
};

template <typename U, typename... Args>
class pameasFactory : public AbstractFactory<Args...> {
public:
    using Creator = std::function<std::unique_ptr<U>(Args...)>;
    virtual ~pameasFactory() = default;

    int nppsz = 0;

    virtual void registerCreator(const std::string& id, Creator creator) = 0;

    // Convenience template so users don't have to write lambdas manually
    template <typename T>
    // requires std::derived_from<T, AbstractMeas> && (!std::is_abstract_v<T>)
    void registerClass()
    {
        auto creator = [](Args... args) -> std::unique_ptr<U> {
            return std::make_unique<T>(std::forward<Args>(args)...);
        };
        std::string name = creator(Args{}...)->shortname;
        registerCreator(name, std::move(creator));
        // Calls T::getName() directly without creating a T instance
        // registerCreator(T::token, [](Args... args) -> std::unique_ptr<U> {
            // return std::make_unique<T>(std::forward<Args>(args)...);
        // });
    }
};

// Concrete factory interfaces

class MeasFactory : public pameasFactory<meas,mrecords*> {};
class CritFactory : public pameasFactory<crit,mrecords*> {};
class TallyFactory : public pameasFactory<tally,mrecords*> {};
class SetFactory : public pameasFactory<set,mrecords*> {};
class TupleFactory : public pameasFactory<set,mrecords*> {};
class StringFactory : public pameasFactory<strmeas,mrecords*> {};
class GraphFactory : public pameasFactory<gmeas,mrecords*> {};
class UncastFactory : public pameasFactory<uncastmeas,mrecords*> {};

// Bundle all factories into one context object

struct PameasContext {
    MeasFactory& measFactory;
    CritFactory& critFactory;
    TallyFactory& tallyFactory;
    SetFactory& setFactory;
    TupleFactory& tupleFactory;
    StringFactory& stringFactory;
    GraphFactory& graphFactory;
    UncastFactory& uncastFactory;
};

using FactoryMap = std::map<measuretype,AbstractFactory<mrecords*>*>;

using RegisterPluginFn = void(*)(const FactoryMap&);


#endif //FCLIB_PLUGINAPI_H
