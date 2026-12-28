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


class setitrint : public setitr {
public:
    static constexpr size_t BITS_PER_WORD = 64;

    static constexpr size_t words_for_maxint(int maxint_in) noexcept {
        return (maxint_in < 0) ? 0 : (static_cast<size_t>(maxint_in) / BITS_PER_WORD) + 1;
    }

protected:
    std::shared_ptr<uint64_t[]> data_{};
    uint64_t* words_ = nullptr; // Always points to the active 64-bit word array
public:
    mutable size_t set_bits = 0;
    const size_t sz_parentset;
    const size_t num_words;

    bool ended() const override
    {
        if (computed)
            return pos >= totality.size();
        if (!sizecomputed)
            getsize();
        return pos >= set_bits;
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
        return set_bits;
    }

    // 1. Construct from an owned std::vector<uint64_t> or shared_ptr slice
    setitrint(const uint64_t* slice, const size_t szin)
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

    setitrint(std::unique_ptr<uint64_t[]>&& owned_words, const size_t szin)
    : data_(std::move(owned_words)),
      words_(raw_ptr(data_)),
      sz_parentset(szin),
      num_words(words_for_size(szin-1))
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
    explicit setitrint(const size_t sz_in, bool fill_all = false)
        : sz_parentset(sz_in),
          num_words(words_for_size(sz_in))
    {
        if (num_words > 0) {
            if (fill_all) {
                // Allocate uninitialized and write 1s once (avoids double-writing memory)
                data_ = std::shared_ptr<uint64_t[]>(new uint64_t[num_words]);
                words_ = raw_ptr(data_);
                set_all_bits(words_, sz_parentset, num_words);
                invalidate();
            } else {
                // Zero-initialized 64-bit array
                data_ = std::shared_ptr<uint64_t[]>(new uint64_t[num_words]());
                words_ = raw_ptr(data_);
            }
        }
        set_bits = fill_all ? sz_parentset : 0;
        sz = set_bits;
        sizecomputed = true;
        t = mtdiscrete;
        reset();
    }


    setitrint(const setitrint& other)
       : setitr(other), // Copies base class state (t, pos, totality, etc.)
         sz_parentset(other.sz_parentset),
         num_words(other.num_words),
         data_(other.num_words > 0 ? std::make_shared<uint64_t[]>(other.num_words) : nullptr),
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

    bool iselt(valms v) const override {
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


    setitrint& operator=(const setitrint& other)
    {
        if (this != &other)
        {
            setitrint tmp(other);
            *this = std::move(tmp);
        }
        return *this;
    }
    setitrint(setitrint&&) noexcept = default;
    setitrint& operator=(setitrint&&) noexcept = default;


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
    std::shared_ptr<T[]> data_;
    size_t length;
    // int maxelt = -1;

    virtual valms assignvalms( T elt ) const
    {
        std::cerr << "Abstract ancestor assignvalms called\n";
        valms v; v.t = mtbool; v.v.bv = false; return v;
    }
    size_t getsize() const override
    {
        return length;
    }

    void compute() const override
    {
        if (!elts)
            return; // rely on data_
        // if (!computed)
        // {
            computed = true;
            totality.resize(length);
            for (VERTEX_t i = 0; i < length; ++i) {


                // TO DO


                // totality[i] = assignvalms(data_[i]);
                // maxelt = (i == 0 || elts[i] > maxelt) ? elts[i] : maxelt;
            }
            reset();
        // }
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
        // totality.clear();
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
    setitrtuple(const size_t lengthin, std::shared_ptr<T[]> slice)
        : elts(raw_ptr(slice)), data_(std::move(slice)), length(lengthin)
    {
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

};

template<>
inline valms setitrtuple<LONGINT>::assignvalms( LONGINT elt ) const {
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

/*
class setitrintpair : public setitrint
{
protected:
    int inta;
    int intb;
public:
    void compute() override
    {
        memset(elts,false,sizeof(bool)*(maxint+1));
        elts[inta] = true;
        elts[intb] = true;
        // totality.resize(2);
        // totality[0].t = mtdiscrete;
        // totality[1].t = mtdiscrete;
        // totality[0].v.iv = inta;
        // totality[1].v.iv = intb;
        // computed = true;
        setitrint::compute();
    }
public:
    setitrintpair(int intain, int intbin) : inta{intain}, intb{intbin}, setitrint(intain > intbin ? intain : intbin) {}
};*/

/*
class setitrint2dsymmetric : public setitrint
{
public:
    VERTEX_t dim = 0;
    setitrint2dsymmetric( uint64_t* slice, VERTEX_t dimin ) : setitrint(slice,dimin*dimin) {}
    setitrint2dsymmetric(setitrint&& base, VERTEX_t dim_in)
        : setitrint(std::move(base)), dim(dim_in) {}
    SETITR_ptr clone() const override
    {
        return make_setitr<setitrint2dsymmetric>(*this);
    }
    void compute() const override {
        std::vector<valms> subset_values;
        subset_values.resize(dim*dim);
        VERTEX_t subset_value_count = 0;
        for (VERTEX_t first_vertex = 0; first_vertex+1 < dim; ++first_vertex) {
            for (VERTEX_t second_vertex = first_vertex+1; second_vertex < dim; ++second_vertex) {
                if (test(first_vertex*dim + second_vertex)) {
                    valms value;
                    value.t = mtset;
                    value.seti = make_setitr<setitrintpair>(first_vertex,second_vertex);
                    subset_values[subset_value_count++] = value;
                }
            }
        }

        subset_values.resize(subset_value_count);
        totality.resize(subset_values.size());
        VERTEX_t totality_index = 0;
        for (auto value : subset_values)
            totality[totality_index++] = value;

        computed = true;
    }




};*/
/*
class setitrint2d : public setitr {
public:
    setitr_ptr_t<setitrint> itrint;
    VERTEX_t dim1;
    VERTEX_t dim2;
    void compute() override {
        std::vector<valms> temp;
        temp.resize(dim1*dim2);
        int k = 0;
        for (VERTEX_t i = 0; i < dim1; ++i)
            for (VERTEX_t j = 0; j < dim2; ++j) {
                if (itrint->test(i*dim2 + j)) {
                    valms v;
                    v.t = mtset;
                    v.seti = std::make_shared<setitrintpair>(i,j);
                    // v.seti->// incusecount();
                    temp[k++] = v;
                }
            }

        temp.resize(k);
        // for (auto v : totality)
            // delete v.seti;
        totality.resize(temp.size());
        int i = 0;
        for (auto v : temp)
            totality[i++] = v;

        computed = true;
        reset();
    }
    setitrint2d( VERTEX_t dim1in, VERTEX_t dim2in) : dim1{dim1in}, dim2{dim2in}, itrint{make_setitr<setitrint>(dim1in*dim2in > 0 ? dim1in*dim2in - 1 : INT_MAX)} {}
    setitrint2d( VERTEX_t dim1in, VERTEX_t dim2in, setitr_ptr_t<setitrint> itrintin ) : dim1{dim1in}, dim2{dim2in}, itrint{std::move(itrintin)} {}
    ~setitrint2d()
    {
        // delete itrint;
    }
};
inline void demirrorelts( const int dim1, bool* elts) {
    for (VERTEX_t i = 0; i < dim1; ++i)
        for (VERTEX_t j = 0; j < i; ++j)
            elts[i*dim1 + j] = false;
}*/

class setitr2dwrapper : public setitrint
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
        : setitrint(static_cast<size_t>(dim_in) * words_for_size(dim_in) * 64),
          words_per_row(words_for_size(dim_in)),
          dim{dim_in} {}

    setitr2dwrapper(const uint64_t* slice, const VERTEX_t dim_in)
        : setitrint(slice, static_cast<size_t>(dim_in) * words_for_size(dim_in) * 64),
          words_per_row(words_for_size(dim_in)),
          dim{dim_in} {}

    setitr2dwrapper(std::unique_ptr<uint64_t[]>&& owned_words, const VERTEX_t dim_in)
        : setitrint(std::move(owned_words), static_cast<size_t>(dim_in) * words_for_size(dim_in) * 64),
          words_per_row(words_for_size(dim_in)),
          dim{dim_in} {}

    setitr2dwrapper(const setitr2dwrapper& other)
        : setitrint(other),
          words_per_row(other.words_per_row),
          dim{other.dim}
    {
        totality.clear();
        owned_totality.clear();
        computed = false;
        sizecomputed = false;
    }

    size_t getsize() const override
    {
        if (!sizecomputed) {
            sz = count_upper_triangle();
            sizecomputed = true;
        }
        return sz;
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

        computed = true;
        pos = -1;
    }

    bool test(VERTEX_t u, VERTEX_t v) const noexcept {
        const size_t bit_idx = (static_cast<size_t>(u) * words_per_row + (v >> 6)) * 64 + (v & 63);
        return setitrint::test(bit_idx);
    }

    ~setitr2dwrapper() override = default;

    SETITR_ptr clone() const override {
        auto res = make_setitr<setitr2dwrapper>(*this);
        res->t = t;
        return res;
    }
};






class setitrsubset : public setitrint {
    mutable std::vector<size_t> totality_internal;
public:
    const setitr& superset;

    const valms& getnext() const override
    {
        auto idx = setitrint::getnext().v.iv;
        if (!superset.computed)
            superset.compute();
        return *superset.totality[idx];
    }

    void compute() const override
    {
        // replace each totality item in the ancestor
        setitrint::compute();
        if (!superset.computed)
            superset.compute();
        totality_internal.clear();
        for (auto v : totality)
            totality_internal.push_back(v->v.iv);
        totality.clear();
        for (auto i : totality_internal)
        {
            totality.push_back(superset.totality[i]);
        }
        sz = totality.size();
        computed = true;
    }
    size_t getsize() const override
    {
        return setitrint::getsize();
    }

    setitrsubset(const setitr& supersetin)
        : setitrint(supersetin.getsize()), superset{supersetin}
    {
        t = supersetin.t;
        pos = -1;
    };

    setitrsubset(const setitr& supersetin, const uint64_t* slice)
        : setitrint(slice, supersetin.getsize()), superset(supersetin)
    {
        t = supersetin.t;
        pos = -1;
    }

    setitrsubset(const setitr& supersetin, std::unique_ptr<uint64_t[]>&& owned_words)
    : setitrint(std::move(owned_words), supersetin.getsize()), superset(supersetin)
    {
        t = supersetin.t;
        pos = -1;
    }

    setitrsubset(const setitrsubset& other)
       : setitrint(other), // Copies base class state (t, pos, totality, etc.)
         superset(other.superset)
    {
        if (data_ && other.data_)
        {
            std::copy_n(raw_ptr(other.data_), num_words, raw_ptr(data_));
        }
        words_ = raw_ptr(data_);
    }


    ~setitrsubset() {}

    SETITR_ptr clone() const override {
        return make_setitr<setitrsubset>(*this);
    }

};










//////////////////////////////////////////////////////////////////////////////////////////
/// originally in ameas.h
///







class setitrpowerset : public setitr
{

protected:
    SETITR_ptr owned_superset;
    const size_t supersetsize;
    const SETITR_ptr supersetitr;
    mutable itrpos supersetpos;
    abstractmakesubset* subsetmaker = nullptr;

    std::unique_ptr<setitrint> mask_ = nullptr;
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
        mask_ = std::make_unique<setitrint>(supersetsize);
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
      mask_(other.mask_ ? std::make_unique<setitrint>(*other.mask_) : nullptr),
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
