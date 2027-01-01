//
// Created by peter on 2026-12-28.
//

#ifndef FLAGCALC_EVAL_QUANTIFIERS_H
#define FLAGCALC_EVAL_QUANTIFIERS_H




#include <functional>
#include <iostream>
#include <memory>
#include <unordered_map>
#include "eval_formulaclass.h"
#include "eval_records.h"


enum class StorageMode { CPU, Threaded, CUDA };
enum class FilterMode { None, WithCriterion };
enum class SubsetMode { None, WithSubset };

struct QuantifierKey {
    formulaoperator op;
    StorageMode storage;
    FilterMode filter;
    SubsetMode subset;

    bool operator==(const QuantifierKey& other) const noexcept = default;
};

struct QuantifierKeyHash {
    size_t operator()(const QuantifierKey& k) const noexcept {
        size_t h1 = std::hash<int>{}(static_cast<int>(k.op));
        size_t h2 = std::hash<int>{}(static_cast<int>(k.storage));
        size_t h3 = std::hash<int>{}(static_cast<int>(k.filter));
        size_t h4 = std::hash<int>{}(static_cast<int>(k.subset));
        return h1 ^ (h2 << 1) ^ (h3 << 2) ^ (h4 << 3);
    }
};


class QuantifierFactory {
public:
    using CreatorFn  = const valms* (*)( evalmformula& emf,
                                        const formulaclass& fc,
                                        quantifiermanager& qm,
                                        namedparams& context,
                                        THREADINDEX_t threadnumber);


    static QuantifierFactory& instance() {
        static QuantifierFactory factory;
        return factory;
    }

    // Register one combination at a time
    bool register_creator(QuantifierKey key, CreatorFn fn) {
        registry_[key] = fn;
        return true;
    }

    bool is_implemented(QuantifierKey key) const noexcept {
        return registry_.contains(key);
    }

    void set_fallback(CreatorFn fn) {
        fallback_ = fn;
    }


    const valms* dispatch(QuantifierKey key,
                          evalmformula& emf,
                          const formulaclass& fc,
                          quantifiermanager& qm,
                          namedparams& context,
                          THREADINDEX_t threadnumber) const
    {
        if (auto it = registry_.find(key); it != registry_.end()) {
            return it->second(emf, fc, qm, context, threadnumber);
        }
        if (fallback_) {
            return fallback_(emf, fc, qm, context, threadnumber);
        }
        std::cerr << "Unimplemented quantifier combination: op=" << static_cast<int>(key.op)
                  << ", storage=" << static_cast<int>(key.storage)
                  << ", filter=" << static_cast<int>(key.filter)
                    << ", subset=" << static_cast<int>(key.subset) << "\n";
        return &FALSE_VALMS;
    }

private:
    std::unordered_map<QuantifierKey, CreatorFn, QuantifierKeyHash> registry_;
    CreatorFn fallback_;
};




#endif //FLAGCALC_EVAL_QUANTIFIERS_H