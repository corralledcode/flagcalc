//
// Created by peter on 2026-12-25.
//
// The only derived (descendant) of setitr not here is setitrformulae,
// found now in ../measures/sentential.h (it requiring ameas.h)


#ifndef FLAGCALC_SETITRDESCENDANTS_H
#define FLAGCALC_SETITRDESCENDANTS_H

#include "../evaluate/eval_formulaclass.h"
#include "setitr.h"
#include "setitr_fast.h"

class abstractsetitrint : public setitr {
public:
    static constexpr size_t BITS_PER_WORD = 64;

protected:
    std::unique_ptr<uint64_t[]> data_{};
    uint64_t* words_ = nullptr; // Always points to the active 64-bit word array
public:
    mutable size_t set_bits = 0;
    const size_t sz_parentset;
    const size_t num_words;

    uint64_t* mutable_words() noexcept { return data_.get(); }
    const uint64_t* words() const noexcept { return words_; }

    bool ended() const override
    {
        if (computed)
            return pos < 0 ? totality.size() == 0 : pos >= totality.size();
        if (!sizecomputed)
            getsize();
        return pos < 0 ? set_bits == 0 : static_cast<size_t>(pos) >= set_bits;
    }

    const valms& getnext() const override
    {
        if (!computed)
            compute();
        return *totality[++pos];
    }
    void reset() const override
    {
        setitr::reset();
    }

    size_t getsize() const override
    {
        if (!sizecomputed) {
            set_bits = count_set_bits(raw_ptr(data_), num_words);
            sizecomputed = true;
        }
        sz = set_bits;
        return sz;
    }

    // 1. Construct from an owned std::vector<uint64_t> or shared_ptr slice
    abstractsetitrint(const uint64_t* slice, const size_t szin)
        : num_words(words_for_size(szin)), sz_parentset(szin)
    {
        t = mtdiscrete;
        if (num_words > 0) {
            data_ = std::make_unique<uint64_t[]>(num_words); // or std::shared_ptr<uint64_t[]>
            words_ = raw_ptr(data_);
            if (slice) {
                std::copy_n(slice, num_words, words_);
            } else {
                std::fill_n(words_, num_words, uint64_t{0});
            }
        } else {
            words_ = nullptr;
        }
        reset();
    }

    abstractsetitrint(std::unique_ptr<uint64_t[]>&& owned_words, const size_t szin)
    : data_(std::move(owned_words)),
      words_(raw_ptr(data_)),
      sz_parentset(szin),
      num_words(words_for_size(szin))
    {
        t = mtdiscrete;
        reset();
    }


    void clear() noexcept {
        if (data_ && num_words > 0) {
            std::fill_n(data_.get(), num_words, uint64_t{0});
        }
        sz = 0;
        sizecomputed = true;   // Known to be 0 immediately without recounting
        computed = false;
        totality.clear();
        owned_totality.clear();
        pos = -1;
    }
    void invalidate() override
    {
        setitr::invalidate();
        sizecomputed = false;
    }

    // 2. Construct and allocate packed words (zero-initialized by default, or all 1s if fill_all == true)
    explicit abstractsetitrint(const size_t sz_in, bool fill_all = false)
        : sz_parentset(sz_in),
          num_words(words_for_size(sz_in))
    {
        if (num_words > 0) {
            if (fill_all) {
                // Allocate uninitialized and write 1s once (avoids double-writing memory)
                data_ = std::unique_ptr<uint64_t[]>(new uint64_t[num_words]);
                words_ = raw_ptr(data_);
                set_all_bits(words_, sz_parentset, num_words);
                invalidate();
            } else {
                // Zero-initialized 64-bit array
                data_ = std::unique_ptr<uint64_t[]>(new uint64_t[num_words]());
                words_ = raw_ptr(data_);
            }
        }
        set_bits = fill_all ? sz_parentset : 0;
        sz = set_bits;
        sizecomputed = true;
        t = mtdiscrete;
        reset();
    }


    abstractsetitrint(const abstractsetitrint& other)
       : setitr(other), // Copies base class state (t, pos, totality, etc.)
         sz_parentset(other.sz_parentset),
         num_words(other.num_words),
         data_(other.num_words > 0 ? std::make_unique<uint64_t[]>(other.num_words) : nullptr),
        set_bits(other.set_bits)
    {
        if (data_ && other.data_)
        {
            std::copy_n(raw_ptr(other.data_), num_words, raw_ptr(data_));
        }
        words_ = raw_ptr(data_);
    }

    // Element accessors
    bool test(size_t i) const noexcept {
        return (words_[i >> 6] >> (i & 63)) & 1ULL;
    }

    void set(size_t i) noexcept {
        words_[i >> 6] |= (1ULL << (i & 63));
    }

    void reset(size_t i) const noexcept {
        words_[i >> 6] &= ~(1ULL << (i & 63));
    }

    bool iselt(const valms& v) const override {
        const int idx = v.v.iv;
        if (idx < 0 || idx >= sz_parentset) return false;
        return test(static_cast<size_t>(idx));
    }

    // Fast compute(): skips 64 zeros at a time and jumps directly to set bits
    void compute() const override {
        totality.clear();
        owned_totality.clear();
        if (num_words == 0) {
            computed = true;
            return;
        }

        const size_t n = getsize();
        owned_totality.reserve(n);
        totality.reserve(n);

        const uint64_t* __restrict p = words_;
        for (size_t w = 0; w < num_words; ++w) {
            uint64_t word = p[w];
            const size_t base = static_cast<size_t>(w * BITS_PER_WORD);
            while (word != 0) {
                unsigned bit = std::countr_zero(word);
                valms& slot = owned_totality.emplace_back();
                slot.t = measuretype::mtdiscrete;
                slot.v.iv = base + static_cast<LONGINT>(bit);
                totality.push_back(&slot);

                word &= (word - 1);
            }
        }
        computed = true;
    }

    uint64_t* data() noexcept { return words_; }
    const uint64_t* data() const noexcept { return words_; }


    // Lightweight proxy so `s[i] = true;` and `s[i] = false;` work like bool&
    class BitRef {
        uint64_t& word_;
        uint64_t mask_;
    public:
        BitRef(uint64_t& word, uint64_t mask) noexcept : word_(word), mask_(mask) {}

        // Read as bool: `bool b = s[i];` or `if (s[i])`
        operator bool() const noexcept {
            return (word_ & mask_) != 0;
        }

        // Write a bool: `s[i] = true;`
        BitRef& operator=(bool val) noexcept {
            if (val) word_ |= mask_;
            else     word_ &= ~mask_;
            return *this;
        }

        // Copy assignment between two bits: `s1[i] = s2[j];`
        BitRef& operator=(const BitRef& other) noexcept {
            return *this = static_cast<bool>(other);
        }
    };

    // Read-only access on const objects (returns plain bool, zero proxy overhead)
    bool operator[](size_t i) const noexcept {
        return (words_[i >> 6] >> (i & 63)) & 1ULL;
    }

    // Read/write access on non-const objects
    BitRef operator[](size_t i) noexcept {
        return BitRef(words_[i >> 6], 1ULL << (i & 63));
    }


    abstractsetitrint& operator=(const abstractsetitrint& other)
    {
        if (this != &other)
        {
            abstractsetitrint tmp(other);
            *this = std::move(tmp);
        }
        return *this;
    }
    abstractsetitrint(abstractsetitrint&&) noexcept = default;
    abstractsetitrint& operator=(abstractsetitrint&&) noexcept = default;


    SETITR_ptr clone() const override
    {
        return make_setitr<abstractsetitrint>(*this);
    }

};

class setitrint : public abstractsetitrint {
public:
    using abstractsetitrint::abstractsetitrint; // Inherits all constructors
    SETITR_ptr clone() const override
    {
        return make_setitr<setitrint>(*this);
    }

};

template<typename T>
class setitrtuple : public setitr
{
public:
    T* elts = nullptr;
    std::unique_ptr<T[]> data_ = nullptr;
    size_t length = 0;
    // int maxelt = -1;

    size_t getsize() const override
    {
        return length;
    }

    void compute() const override
    {
        if (!elts)
            return; // rely on data_
        if (computed)
            return;
        owned_totality.clear();
        totality.clear();
        owned_totality.reserve(length);
        totality.reserve(length);
        for (VERTEX_t i = 0; i < length; ++i)
        {
            valms& slot = owned_totality.emplace_back(assignvalms(elts[i]));
            totality.push_back(&slot);
        }
        computed = true;
        sz = totality.size();
        sizecomputed = true;
        reset();
    }
    void setlength( const size_t lengthin )
    {
        if (elts)
            free(elts);
        length = lengthin;
        if (length > 0)
        {
            elts = static_cast<T*>(malloc(length * sizeof(T)));
            // memset(elts, true, (maxint+1)*sizeof(T));
        } else
            elts = nullptr;
        computed = false;
        sz = length;
        sizecomputed = true;
        reset();
    }
    setitrtuple(const VERTEX_t lengthin) : elts(nullptr)
    {
        setlength(lengthin);
        reset();
    }
    setitrtuple(const VERTEX_t lengthin, T* eltsin) : elts(eltsin), length(lengthin)
    {
        reset();
    }
    setitrtuple(std::vector<T>& vecin)
    {
        setlength(vecin.size());
        for (VERTEX_t i = 0; i < length; ++i)
            elts[i] = vecin[i];
        reset();
    }
    setitrtuple(const size_t lengthin, std::unique_ptr<T[]> slice)
        : elts(raw_ptr(slice)), data_(std::move(slice)), length(lengthin)
    {
        reset();
    }
    setitrtuple(const std::vector<T>& vecin)
        : elts(new T[vecin.size()]), length(vecin.size())
    {
        for (VERTEX_t i = 0; i < length; ++i)
            elts[i] = vecin[i];
        reset();
    }

    T& operator[](size_t i) { return elts[i]; }
    const T& operator[](size_t i) const { return elts[i]; }

    ~setitrtuple() override {
        // Only free elts if it was allocated with malloc (not owned by data_)
        if (!data_ && elts) {
            std::free(elts);
        }
    }

    SETITR_ptr clone() const override {
        T* newelts = new T[length];
        for (VERTEX_t i = 0; i < length; ++i)
            newelts[i] = elts[i];
        return make_setitr<setitrtuple<T>>(length,newelts);
    }

    virtual valms assignvalms(const T& elt) const {
        valms v{};
        if constexpr (std::is_same_v<T, valms>) {
            return elt;
        } else if constexpr (std::is_same_v<T, bool> || std::is_same_v<T, uint8_t>) {
            v.t = mtbool;
            v.v.bv = (elt != 0);
        } else if constexpr (std::is_integral_v<T>) {
            v.t = mtdiscrete;
            v.v.iv = static_cast<LONGINT>(elt);
        } else if constexpr (std::is_floating_point_v<T>) {
            v.t = mtcontinuous;
            v.v.dv = static_cast<double>(elt);
        } else if constexpr (std::is_same_v<T, std::string*>) {
            v.t = mtstring;
            v.v.rv = elt ? new std::string(*elt) : nullptr;
        } else if constexpr (std::is_same_v<T, neighborstype*>) {
            v.t = mtgraph;
            v.v.nsv = elt;
        } else if constexpr (std::is_same_v<T, SETITR_ptr>) {
            v.t = mtset;
            v.seti = elt ? elt->clone() : nullptr;
        } else if constexpr (std::is_pointer_v<T> &&
                           std::is_base_of_v<setitr, std::remove_pointer_t<T>>) {
            v.t = mttuple; // Or elt ? elt->t : mttuple
            v.seti = elt ? elt->clone() : nullptr; // Clones so ~valms() never double-frees!
        } else {
            static_assert(sizeof(T) == 0, "Unsupported element type T in setitrtuple<T>");
        }

        return v;
    }
};

/*
template<>
inline valms setitrtuple<LONGINT>::assignvalms( const LONGINT& elt ) const override {
    valms v;
    v.t = mtdiscrete;
    v.v.iv = elt;
    return v;
}
template<>
inline valms setitrtuple<int>::assignvalms( int elt ) const {
    valms v;
    v.t = mtdiscrete;
    v.v.iv = elt;
    return v;
}
template<>
inline valms setitrtuple<double>::assignvalms( double elt ) const {
    valms v;
    v.t = mtcontinuous;
    v.v.dv = elt;
    return v;
}
template<>
inline valms setitrtuple<bool>::assignvalms( bool elt ) const {
    valms v;
    v.t = mtbool;
    v.v.bv = elt;
    return v;
}
template<>
inline valms setitrtuple<BOOL_t>::assignvalms( BOOL_t elt ) const {
    valms v;
    v.t = mtbool;
    v.v.bv = elt;
    return v;
}
template<>
inline valms setitrtuple<VERTEX_t>::assignvalms( VERTEX_t elt ) const {
    valms v;
    v.t = mtdiscrete;
    v.v.iv = elt;
    return v;
}
template<>
inline valms setitrtuple<EDGE_t>::assignvalms( EDGE_t elt ) const {
    valms v;
    v.t = mtdiscrete;
    v.v.iv = elt;
    return v;
}
*/

class setitrintpair : public setitr
{
protected:
    const VERTEX_t inta;
    const VERTEX_t intb;

public:
    void compute() const override
    {
        owned_totality.resize(2);
        owned_totality[0].t = mtdiscrete;
        owned_totality[0].v.iv = inta;
        owned_totality[1].t = mtdiscrete;
        owned_totality[1].v.iv = intb;

        totality.resize(2);
        totality[0] = &owned_totality[0];
        totality[1] = &owned_totality[1];

        sz = 2;
        sizecomputed = true;
        pos = -1;
        computed = true;
    }

    size_t getsize() const override
    {
        return 2;
    }

    setitrintpair(VERTEX_t intain, VERTEX_t intbin)
        : inta{intain}, intb{intbin}
    {
        compute();
        reset();
    }

    SETITR_ptr clone() const override
    {
        auto res = make_setitr<setitrintpair>(inta, intb);
        res->t = t;
        return res;
    }
};

class setitr2dwrapper : public abstractsetitrint
{
protected:
    mutable size_t words_per_row;

    // Fast upper-triangle edge count using hardware POPCNT (no heap allocations)
    size_t count_upper_triangle() const noexcept {
        size_t count = 0;
        for (VERTEX_t u = 0; u + 1 < dim; ++u) {
            const uint64_t* row = words_ + static_cast<size_t>(u) * words_per_row;
            const size_t start_col  = static_cast<size_t>(u) + 1;
            const size_t start_word = start_col >> 6;
            const size_t start_bit  = start_col & 63;

            for (size_t w = start_word; w < words_per_row; ++w) {
                uint64_t word = row[w];
                if (w == start_word && start_bit != 0) {
                    word &= (~uint64_t{0} << start_bit);
                }
                count += static_cast<size_t>(std::popcount(word));
            }
        }
        return count;
    }

public:
    const VERTEX_t dim;

    explicit setitr2dwrapper(const VERTEX_t dim_in)
        : abstractsetitrint(static_cast<size_t>(dim_in) * words_for_size(dim_in) * 64),
          words_per_row(words_for_size(dim_in)),
          dim{dim_in} {}

    setitr2dwrapper(const uint64_t* slice, const VERTEX_t dim_in)
        : abstractsetitrint(slice, static_cast<size_t>(dim_in) * words_for_size(dim_in) * 64),
          words_per_row(words_for_size(dim_in)),
          dim{dim_in} {}

    setitr2dwrapper(std::unique_ptr<uint64_t[]>&& owned_words, const VERTEX_t dim_in)
        : abstractsetitrint(std::move(owned_words), static_cast<size_t>(dim_in) * words_for_size(dim_in) * 64),
          words_per_row(words_for_size(dim_in)),
          dim{dim_in} {}

    setitr2dwrapper(const setitr2dwrapper& other)
        : abstractsetitrint(other),
          words_per_row(other.words_per_row),
          dim{other.dim}
    {
        set_bits = other.set_bits;
        sizecomputed = other.sizecomputed;
    }

    void compute() const override
    {
        totality.clear();
        owned_totality.clear();

        // Exact edge count upfront prevents any reallocation of owned_totality
        const size_t exact_edges = getsize();
        owned_totality.reserve(exact_edges);
        totality.reserve(exact_edges);

        for (VERTEX_t u = 0; u + 1 < dim; ++u) {
            const uint64_t* row = words_ + static_cast<size_t>(u) * words_per_row;
            const size_t start_col  = static_cast<size_t>(u) + 1;
            const size_t start_word = start_col >> 6;
            const size_t start_bit  = start_col & 63;

            for (size_t w = start_word; w < words_per_row; ++w) {
                uint64_t word = row[w];
                if (w == start_word && start_bit != 0) {
                    word &= (~uint64_t{0} << start_bit);
                }
                while (word != 0) {
                    const VERTEX_t v = static_cast<VERTEX_t>((w << 6) + std::countr_zero(word));
                    valms& pair = owned_totality.emplace_back();
                    pair.t = mtset;
                    pair.seti = make_setitr<setitrintpair>(u, v);
                    totality.push_back(&pair); // Safe: capacity is guaranteed >= exact_edges
                    word &= (word - 1);
                }
            }
        }

        sz = owned_totality.size();
        sizecomputed = true;
        computed = true;
        pos = -1;
    }

    bool test(VERTEX_t u, VERTEX_t v) const noexcept {
        const size_t bit_idx = (static_cast<size_t>(u) * words_per_row + (v >> 6)) * 64 + (v & 63);
        return abstractsetitrint::test(bit_idx);
    }

    ~setitr2dwrapper() override = default;

    SETITR_ptr clone() const override {
        auto res = make_setitr<setitr2dwrapper>(*this);
        res->t = t;
        return res;
    }
};

class setitrsubset : public abstractsetitrint {
    mutable std::vector<size_t> totality_internal;
public:
    const setitr* superset;

    const valms& getnext() const override
    {
        auto idx = abstractsetitrint::getnext().v.iv;
        if (!superset->computed)
            superset->compute();
        return *totality[idx];
    }

    void compute() const override
    {
        // replace each totality item in the ancestor
        abstractsetitrint::compute();
        if (!superset->computed)
            superset->compute();
        totality_internal.clear();
        for (auto v : totality)
            totality_internal.push_back(v->v.iv);
        totality.clear();
        for (auto i : totality_internal)
        {
            totality.push_back(superset->totality[i]);
        }
        sz = totality.size();
        sizecomputed = true;
        computed = true;
    }
    size_t getsize() const override
    {
        return abstractsetitrint::getsize();
    }

    setitrsubset(const setitr* supersetin)
        : abstractsetitrint(supersetin->getsize()), superset{supersetin}
    {
        t = supersetin->t;
    };

    setitrsubset(const setitr* supersetin, const uint64_t* slice)
        : abstractsetitrint(slice, supersetin->getsize()), superset(supersetin)
    {
        t = supersetin->t;
    }

    setitrsubset(const setitr* supersetin, std::unique_ptr<uint64_t[]>&& owned_words)
    : abstractsetitrint(std::move(owned_words), supersetin->getsize()), superset(supersetin)
    {
        t = supersetin->t;
    }

    setitrsubset(const setitrsubset& other)
       : abstractsetitrint(other), // Copies base class state (t, pos, totality, etc.)
         superset(other.superset)
    {
        if (data_ && other.data_)
        {
            std::copy_n(raw_ptr(other.data_), num_words, raw_ptr(data_));
        }
        words_ = raw_ptr(data_);
    }


    ~setitrsubset() = default;

    SETITR_ptr clone() const override {
        return make_setitr<setitrsubset>(*this);
    }

};


//////////////////////////////////////////////////////////////////////////////////////////
/// originally in ameas.h


class setitrpowerset : public setitr
{

protected:
    SETITR_ptr owned_superset;
    const size_t supersetsize;
    const setitr* supersetitr;
    mutable itrpos supersetpos;
    abstractmakesubset* subsetmaker = nullptr;

    std::unique_ptr<abstractsetitrint> mask_ = nullptr;
    uint64_t last_word_mask;
    mutable bool done_ = false;
public:
    explicit setitrpowerset(const SETITR_ptr setin)
        : supersetitr(setin),                      // setin.clone()),
          supersetpos(supersetitr->getitrpos()),
          subsetmaker(getsubsetmaker(raw_ptr(supersetitr))),
        setitr(), supersetsize(setin->getsize())
    {
        t = mtset;
        mask_ = std::make_unique<abstractsetitrint>(supersetsize);
        if (supersetsize == 0)
        {
            last_word_mask = 0;
        } else
        {
            const size_t rem = supersetsize & 63; // N % 64
            last_word_mask = (rem == 0) ? ~uint64_t{0} : ((uint64_t{1} << rem) - 1);
        }
        pos = -1;
    }


    bool ended() const override
    {
        if (pos + 1 < static_cast<LONGINT>(totality.size()))
            return false;
        return done_;
    }

    static bool next_subset_all(uint64_t* __restrict curr, size_t num_words, uint64_t last_word_mask) {
        if (num_words == 0) return false;

        // 1. Full 64-bit words: simple unsigned wrap-around addition
        for (size_t w = 0; w < num_words - 1; ++w) {
            if (++curr[w] != 0) {
                return true; // No carry out of this 64-bit word
            }
        }

        // 2. Final word: mask to valid bit count N % 64
        curr[num_words - 1] = (curr[num_words - 1] + 1) & last_word_mask;
        return curr[num_words - 1] != 0;
    }


    void compute() const override
    {
        while (!ended()) {
            getnext();
        }
        computed = true;
        sz = totality.size();
        sizecomputed = true;
        reset();
    }

    const valms& getnext() const override
    {
        if (++pos < static_cast<long long>(totality.size())) {
            return *totality[pos];
        }
        if (done_) {
            static const valms empty = [] {
                valms v;
                v.t = mtbool;
                return v;
            }();
            return empty;
        }

        // Reserve full powerset capacity on first step so owned_totality never reallocates
        if (owned_totality.capacity() == 0) {
            const size_t total = getsize();
            owned_totality.reserve(total);
            totality.reserve(total);
        }

        valms& slot = owned_totality.emplace_back();
        slot.t = mtset;
        slot.seti = subsetmaker->makesubset(mask_->data());
        totality.push_back(&slot);

        done_ = !next_subset_all(mask_->data(), mask_->num_words, last_word_mask);
        return slot;
    }

    void invalidate() override
    {
        setitr::invalidate();
        owned_totality.clear();
        mask_->clear(); // Reset bitmask back to all zeros (empty subset)
        done_ = false;  // Even when supersetsize == 0, P(empty) contains 1 element: the empty set
    }


    size_t getsize() const override
    {
        return size_t{1} << supersetsize;
    }

    ~setitrpowerset() override
    {
        delete subsetmaker;
    }
private:

    setitrpowerset(const setitrpowerset& other)
    : setitr(other), // Copies t, computed, totality, pos
      supersetitr(other.supersetitr),
      supersetpos(supersetitr ? supersetitr->getitrpos() : itrpos()),
      subsetmaker(supersetitr ? getsubsetmaker(raw_ptr(supersetitr)) : nullptr),
      supersetsize(other.supersetsize),
      mask_(other.mask_ ? std::make_unique<abstractsetitrint>(*other.mask_) : nullptr),
      last_word_mask(other.last_word_mask),
      done_(other.done_)
    {
        t = mtset;
    }
public:
    SETITR_ptr clone() const override
    {
        return static_cast<SETITR_ptr_t<setitrpowerset>>(new setitrpowerset(*this));
    }

};


#endif //FLAGCALC_SETITRDESCENDANTS_H
