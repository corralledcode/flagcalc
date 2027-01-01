//
// Created by peter on 2026-12-25.
//

#ifndef FLAGCALC_SETITR_H
#define FLAGCALC_SETITR_H
#include "types/types.h"
#include <deque>
#include "types/valms.h"

class setitr;
class itrpos;

bool setsubseteq( itrpos& in1, itrpos& in2);
bool tupleeq( itrpos& in1, itrpos& in2);

using params = std::vector<const valms*>;

using namedparam = std::pair<std::string,const valms*>;
// using namedparams = std::vector<namedparam>;

#include <cstddef>
#include <deque>
#include <string>
#include <utility>
#include <vector>

class namedparams
{
protected:
    mutable std::deque<valms> valms_pool {};

    valms& alloc_valms(measuretype type) const
    {
        // Construct directly inside valms_pool (no `new`, no memory leak)
        valms& slot = valms_pool.emplace_back();
        slot.t = type;
        return slot;
    }

public:
    std::vector<namedparam> params;
    std::string shortname;
    std::string name;

    // Add a helper method on namedparams:
    valms& replace_value(size_t idx, measuretype type = measuretype::mtuncast) {
        valms& slot = alloc_valms(type); // Appends new mutable valms to valms_pool
        params[idx].second = &slot;      // Points params[idx] to the new valms (valid C++!)
        return slot;
    }

    namedparams() = default;

    // Move operations: std::deque transfers its heap blocks without invalidating &v pointers!
    namedparams(namedparams&&) noexcept = default;
    namedparams& operator=(namedparams&&) noexcept = default;

    // Copy constructor: re-binds pointers into the new object's valms_pool so they don't dangle
    namedparams(const namedparams& other)
        : shortname(other.shortname), name(other.name)
    {
        params.reserve(other.params.size());
        for (const auto& p : other.params) {
            if (p.second) {
                valms& slot = valms_pool.emplace_back(*p.second);
                params.emplace_back(p.first, &slot);
            } else {
                params.emplace_back(p.first, nullptr);
            }
        }
    }

    namedparams& operator=(const namedparams& other)
    {
        if (this != &other) {
            namedparams tmp(other);
            *this = std::move(tmp);
        }
        return *this;
    }

    // Subscript operators (non-const for mutation, const for read-only access)
    namedparam& operator[](size_t idx) noexcept { return params[idx]; }
    const namedparam& operator[](size_t idx) const noexcept { return params[idx]; }

    // Size and convenience helpers
    size_t size() const noexcept { return params.size(); }
    bool empty() const noexcept { return params.empty(); }

    void add_parameter(measuretype type, const std::string& param_name)
    {
        valms& v = alloc_valms(type);
        params.emplace_back(param_name, &v);
    }
};



class setitr {
protected:
public:
    mutable size_t sz = 0; // be very careful comparing this to signed ints: it doesn't work!
    mutable bool sizecomputed = false;
    mutable std::vector<CONSTVALMS_t> totality {};
    mutable std::vector<valms> owned_totality {};
    itrpos getitrpos(const bool track = true) const;
    mutable bool computed = false;
    mutable LONGINT pos = -1;
    virtual size_t getsize() const
    {
        if (!sizecomputed)
        {
            if (!computed)
                compute();
            sz = totality.size();
            sizecomputed = true;
        }
        return sz;
    }
    measuretype t = mtdiscrete;
    virtual void reset() const
    {
        pos = -1;
    }
    virtual void compute() const {computed = true; sz = totality.size(); sizecomputed = true;};
    virtual bool ended() const
    {
        if (pos < 0)
            return getsize() == 0;
        return pos+1 >= static_cast<long long int>(getsize());
    }
    virtual const valms& getnext() const
    {
        if (ended())
        {
            std::cerr << "indexing beyond end of setitr\n";
            static const valms empty_val {};
            return empty_val; // or a default constructed VALMS_t
        }
        if (!computed)
            compute();
        return *totality[++pos];
    }
    virtual bool iselt( const valms& v ) const {
        reset();
        while (!ended()) {
            const valms& u = getnext();
            if (mtareequal(v,u))
                return true;
        }
        return false;
    }
    virtual bool iselt( CONSTVALMS_t v ) const {
        return v ? iselt(*v) : false;
    }
    virtual void invalidate ()
    {
        totality.clear();
        owned_totality.clear();
        computed = false;
        sizecomputed = false;
        sz = 0;
        reset();
    }
    virtual void cleanup() {totality.clear(); pos = -1;};
    setitr() {}
    explicit setitr( std::vector<const valms*> totalityin ) : totality(std::move(totalityin)),
        sz{totalityin.size()}, computed{true},sizecomputed(true) {}
    explicit setitr(std::vector<valms> ownedin)
    : owned_totality(std::move(ownedin)),
      sz{ownedin.size()},
      computed{true},
      sizecomputed{true}
    {
        totality.reserve(owned_totality.size());
        for (valms& item : owned_totality) {
            totality.push_back(&item);
        }
    }


    virtual ~setitr() = default;

    virtual SETITR_ptr clone() const
    {   // may want to add getitrpos here and make sure totality is computed
        auto res = make_setitr<setitr>(totality);
        res->t = t;
        res->computed = computed;
        return res;
    }
};






class itrpos
{
protected:
    size_t sz_;
public:
    const setitr* parent;
    explicit itrpos(setitr* p) : parent(p),sz_(p->getsize()) {}

    mutable LONGINT pos = -1;

    bool ended() const
    {
        return (static_cast<size_t>(pos+1) >= static_cast<size_t>(parent->getsize()));
    }

    void reset() const { pos = -1; }
    size_t getsize() const { return parent->getsize(); }

    virtual const valms& getnext()
    {
        if (!parent) {
            std::cout << "Null parent in itrpos::getnext()\n";
            return FALSE_VALMS;
        }

        ++pos;

        // 1. Fast path: element is already materialized in parent->totality
        if (pos >= 0 && static_cast<size_t>(pos) < parent->totality.size()) {
            return *parent->totality[pos];
        }

        if (parent->computed) {
            std::cout << "Indexing beyond computed setitr in itrpos::getnext()\n";
            return FALSE_VALMS;
        }

        // 2. Lazy path: advance `parent` until `pos` is reached (signed comparison!)
        const valms* out = nullptr;
        if (pos <= parent->pos)
            parent->reset();
        while (parent->pos < pos && !parent->ended()) {
            out = &parent->getnext();
        }
        // Prefer totality[pos] if parent populated it; otherwise return the last `out` from getnext()
        if (pos >= 0 && static_cast<size_t>(pos) < parent->totality.size()) {
            return *parent->totality[pos];
        }
        if (out) {
            return *out;
        }

        std::cout << "Indexing beyond ended setitr in itrpos::getnext()\n";
        return FALSE_VALMS;
    }





    /*
    virtual const valms& getnext()
    {
        pos++;
        if (parent->computed)
            return *parent->totality[pos];
        if (pos >= 0 && pos < parent->totality.size())
        {
            return *parent->totality[pos]; // No copy, returns reference into totality
        } else
        {
            if (!parent->ended())
            {
                const valms* out = &parent->getnext();
                while (static_cast<size_t>(pos) > parent->pos && !parent->ended())
                    out = &parent->getnext();
                // if (!parent->ended())
                    return *out;
            }
        }
        std::cerr << "itrpos::getnext(): pos=" << pos << ", parent->pos=" << parent->pos << ", parent->ended()=" << parent->ended() << std::endl;
        return FALSE_VALMS;
    }*/

    explicit itrpos(const setitr* p) : parent(p) {}
    // explicit itrpos(const std::shared_ptr<setitr>& parentin) : parent(raw_ptr(parentin)) {}
    explicit itrpos(const std::unique_ptr<setitr>& parentin) : parent(raw_ptr(parentin)) {}
    itrpos() = default;
    ~itrpos() {}
};

inline itrpos setitr::getitrpos(const bool track) const
{
    auto* self = const_cast<setitr*>(this);
    self->reset();
    return itrpos(self);
}

inline bool operator==(const valms& a1, const valms& a2)
{
    switch (a1.t) {
    case measuretype::mtcontinuous:
            switch (a2.t) {
                case measuretype::mtcontinuous: return a1.v.dv == a2.v.dv;
                case measuretype::mtdiscrete: return a1.v.dv == (double)a2.v.iv;
                case measuretype::mtbool: return a1.v.dv == (double)a2.v.bv;
                default: return false;
            }
    case measuretype::mtdiscrete:
            switch (a2.t) {
                case measuretype::mtcontinuous: return a1.v.iv == (int)a2.v.dv;
                case measuretype::mtdiscrete: return a1.v.iv == a2.v.iv;
                case measuretype::mtbool: return a1.v.iv == (int)a2.v.bv;
                default: return false;
            }
    case measuretype::mtbool:
            switch (a2.t) {
                case measuretype::mtcontinuous: return a1.v.bv == (bool)a2.v.dv;
                case measuretype::mtdiscrete: return a1.v.bv == (bool)a2.v.iv;
                case measuretype::mtbool: return a1.v.bv == a2.v.bv;
                default: return false;
                    }
    case measuretype::mtset:
        { // code below assumes both sets sorted
            std::cout << "early code being used...\n"; // as coded, probably not capable of nested sets...
            auto i1 = a1.seti->getitrpos(false);
            auto i2 = a2.seti->getitrpos(false);
            bool match = i1.getsize() == i2.getsize();
            while (match && !i1.ended())
            {
                const auto& v = i1.getnext();
                match = match && !i2.ended() && v == i2.getnext();
            }
            return match;
        }
        default: return false;
    }
}

/*
inline bool operator<(const valms& a1, const valms& a2)
{
    // if (a1.t < a2.t)
        // return true;
    if (a1.t == a2.t)
        switch (a1.t) {
    case measuretype::mtcontinuous:
        return a1.v.dv < a2.v.dv;
    case measuretype::mtdiscrete:
        return a1.v.iv < a2.v.iv;
    case measuretype::mtbool:
        return a1.v.bv < a2.v.bv;
    case measuretype::mtset: {}
        }
    return false;
}


inline bool operator>(const valms& a1, const valms& a2)
{
    return a2 < a1;
}


inline bool operator<=(const valms& a1, const valms& a2)
{
    // if (a1.t < a2.t)
        // return true;
    if (a1 == a2)
        return true;
    if (a1.t == a2.t)
        switch (a1.t) {
    case measuretype::mtcontinuous:
        return a1.v.dv < a2.v.dv;
    case measuretype::mtdiscrete:
        return a1.v.iv < a2.v.iv;
    case measuretype::mtbool:
        return a1.v.bv < a2.v.bv;
    case measuretype::mtset: {}
            // to do...
        }
    return false;
}
inline bool operator>=(const valms& a1, const valms& a2)
{
    return a2 <= a1;
}
*/

////////////////////////////////////////////////////////////////////////
/// Bitmask helper functions

inline size_t words_for_size(size_t sz) {return (sz == 0) ? 0 : ((sz - 1) / 64) + 1;}


// Maps `M`-bit `mask` onto the `M` set bits of `superset` (which has `superset_words` words).
// Writes the resulting subset into `out` (zero-initialized, `superset_words` words).
inline void apply_mask_to_bitset_superset(
    const uint64_t* __restrict superset,
    size_t superset_words,
    const uint64_t* __restrict mask,
    uint64_t* __restrict out)
{
    size_t rank = 0; // Index into `mask` (0 .. M-1)

    for (size_t w = 0; w < superset_words; ++w) {
        uint64_t word = superset[w];
        while (word != 0) {
            // 1. Check if `rank`-th bit of `mask` is set
            if ((mask[rank >> 6] >> (rank & 63)) & uint64_t{1}) {
                // 2. Keep this lowest set bit of `word` in `out[w]`
                out[w] |= (word & -word);
            }
            ++rank;
            word &= (word - 1); // Clear lowest set bit
        }
    }
}


inline size_t count_set_bits(const uint64_t* slice, size_t num_words) noexcept {
    size_t total = 0;
    for (size_t w = 0; w < num_words; ++w) {
        total += static_cast<size_t>(std::popcount(slice[w]));
    }
    return total;
}

inline void set_all_bits(uint64_t* __restrict words, size_t sz, size_t num_words) noexcept {
    if (sz == 0 || num_words == 0) return;

    const size_t full_words = sz >> 6; // sz / 64
    const size_t rem_bits   = sz & 63;  // sz % 64

    // 1. Set all 64 bits to 1 in every full word
    if (full_words > 0) {
        std::fill_n(words, full_words, ~uint64_t{0});
    }

    // 2. For a partial final word, set only the lowest `rem_bits` to 1 (leaving padding bits 0)
    if (rem_bits != 0) {
        words[full_words] = (uint64_t{1} << rem_bits) - 1;
    }
}




inline void destroy_setitr(SETITR_ptr& p) {
#if USE_SMART_SETITR
    p.reset();
#else
    delete p;
    p = nullptr;
#endif
}

inline setitr* release_setitr(SETITR_ptr& p) {
#if USE_SMART_SETITR
    return p.release();
#else
    setitr* raw = p;
    p = nullptr;
    return raw;
#endif
}



#endif //FLAGCALC_SETITR_H