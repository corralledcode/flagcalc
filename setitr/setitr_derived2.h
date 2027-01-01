//
// Created by peter on 2026-12-25.
//

#ifndef FLAGCALC_SETITR_DERIVED2_H
#define FLAGCALC_SETITR_DERIVED2_H

#include "setitr.h"
#include "setitr_derived1.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>
#include <bit>

template<typename T>
class setitrtuple2d : public setitrtuple<setitrtuple<T>*>
{
public:
    using ElemPtr = setitrtuple<T>*;

    valms assignvalms(const ElemPtr& elt) const override
    {
        valms v{};
        v.t = mttuple;
        v.seti = elt ? elt->clone() : nullptr;
        return v;
    }

    explicit setitrtuple2d(const std::vector<ElemPtr>& vecin)
        : setitrtuple<ElemPtr>(vecin) {}
};




/*
template<typename T>
class setitrtuple2d : public setitrtuple<setitrtuple<T>*>
{
public:
    valms assignvalms( const setitrtuple<T>*& elt ) const override
    {
        valms v; v.t = mttuple; v.seti = elt; return v;
    }
    setitrtuple2d(std::vector<setitrtuple<T>*>& vecin) : setitrtuple<setitrtuple<T>*>(vecin) {}
};
*/

class setitrpaths : public setitr
{
public:
    VERTEX_t v1,v2;
    graphtype* g;
    neighborstype* ns;

    void compute() const override
    {
        if (computed)
            return;
        std::vector<std::vector<VERTEX_t>> out {};
        pathsbetweentuples(g,ns,v1,v2,out);
        totality.clear();
        owned_totality.clear();
        if (owned_totality.capacity() == 0) {
            const size_t total = out.size();
            owned_totality.reserve(total);
            totality.reserve(total);
        }
        // totality.resize(out.size());
        for (auto path : out)
        {
            valms& slot = owned_totality.emplace_back();
            slot.t = mttuple;
            slot.seti = make_setitr<setitrtuple<VERTEX_t>>(path);
            totality.push_back(&slot);
        }
        computed = true;
        sz = totality.size();
        sizecomputed = true;
        pos = -1;
    }

    setitrpaths( graphtype* gin, neighborstype* nsin, VERTEX_t v1in, VERTEX_t v2in )
        : g{gin}, ns{nsin}, v1{v1in}, v2{v2in} {}
    ~setitrpaths() {}


};


class setitrcyclesv : public setitr
{
public:
    VERTEX_t v;
    graphtype* g;
    neighborstype* ns;

    void compute() const override
    {
        if (computed)
            return;
        totality.clear();
        owned_totality.clear();
        std::vector<std::vector<VERTEX_t>> out {};
        cyclesvset(g,ns,v,out);
        if (owned_totality.capacity() == 0) {
            const size_t total = out.size();
            owned_totality.reserve(total);
            totality.reserve(total);
        }

        for (auto cycle : out)
        {
            valms& slot = owned_totality.emplace_back();
            slot.t = mttuple;
            slot.seti = make_setitr<setitrtuple<VERTEX_t>>(cycle);
            totality.push_back(&slot);
        }
        sz = totality.size();
        sizecomputed = true;
        computed = true;
        pos = -1;
    }

    setitrcyclesv( graphtype* gin, neighborstype* nsin, VERTEX_t vin )
        : g{gin}, ns{nsin}, v{vin} {
    }
    ~setitrcyclesv() {}

};

class setitrcycles : public setitr
{
public:
    graphtype* g;
    neighborstype* ns;

    void compute() const override
    {
        if (computed)
            return;
        owned_totality.clear();
        totality.clear();
        std::vector<std::vector<VERTEX_t>> out {};
        cyclesset(g,ns,out);
        if (owned_totality.capacity() == 0) {
            const size_t total = out.size();
            owned_totality.reserve(total);
            totality.reserve(total);
        }
        for (auto cycle : out)
        {
            valms& slot = owned_totality.emplace_back();
            slot.t = mttuple;
            slot.seti = make_setitr<setitrtuple<VERTEX_t>>(cycle);
            totality.push_back(&slot);
        }
        sz = totality.size();
        sizecomputed = true;
        computed = true;
        pos = -1;
    }

    setitrcycles( graphtype* gin, neighborstype* nsin )
        : g{gin}, ns{nsin} {}

    ~setitrcycles()
    {
        for (auto p : owned_totality)
            delete p.seti;
    }

};





//////////////////////////
///
///
///


class setitrchoicefunctions : public setitr
{
protected:
    size_t numberoftuples;
    size_t sz;
    mutable size_t howmanycomputed = 0;
    mutable setitr* currentset = {};
    mutable std::vector<valms> currentchoice {};
    std::vector<size_t> respectivesizes {};
public:
    const setitr& supersetitr;
    void reset() const override {pos = -1;}
    size_t getsize() const override {return sz;}
    bool ended() {return pos+1 >= sz;}
    const valms& getnext() const override
    {
        if (++pos < howmanycomputed)
            return *totality[pos];

        valms res;

        if (pos >= sz)
        {
            std::cout << "Indexing beyond size in setitrchoicefunction\n";
            valms w;
            w.t = mtbool;
            w.v.bv = false;
            res = w;
            return res;
        }
        currentset = make_setitr<setitr>(currentchoice);


        // if (owned_totality.capacity() == 0) {
            // const size_t total = out.size();
            // owned_totality.reserve(total);
            // totality.reserve(total);
        // }
        owned_totality.resize(pos+1);
        owned_totality[pos].t = mttuple;
        owned_totality[pos].seti = make_setitr<setitr>(std::move(currentchoice));
        size_t index = 0;

        if (++(currentchoice[index].v.iv) >= respectivesizes[index])
        {
            currentchoice[index].v.iv = 0;
            while (++index < numberoftuples && ++(currentchoice[index].v.iv) >= respectivesizes[index])
            {
               currentchoice[index].v.iv = 0;
            }
        }
        howmanycomputed = pos+1;
        totality[pos] = &owned_totality[pos];
        return *totality[pos];
    }

    // For borrowed sets that already outlive this object:

    // For temporary/newly constructed sets like sitr in Seqset::takemeas:
    explicit setitrchoicefunctions(const setitr* setsin)
        : supersetitr(*setsin) {}

    explicit setitrchoicefunctions(const setitr& setin) : supersetitr{setin}
    {
        t = mttuple;
        numberoftuples = supersetitr.getsize();
        currentchoice.resize(numberoftuples);
        respectivesizes.resize(numberoftuples);
        auto itr = supersetitr.getitrpos(false);
        size_t i = 0;
        sz = itr.ended() ? 0 : 1;
        while (!itr.ended() && sz > 0)
        {
            auto v = itr.getnext();
            respectivesizes[i] = v.seti->getsize();
            sz *= respectivesizes[i];
            currentchoice[i].t = mtdiscrete;
            currentchoice[i++].v.iv = 0;
        }
        sizecomputed = true;
        reset();
    }
    ~setitrchoicefunctions() {}

};


class setitrchoicefunctions2 : public setitr
{
protected:
    size_t numberoftuples;
    size_t sz;
    mutable size_t howmanycomputed = 0;
    mutable setitr* currentset;
    mutable std::vector<valms> currentchoice {};
    std::vector<size_t> respectivesizes {};
public:
    const setitr& supersetitr;

    void reset() const override {pos = -1;}
    size_t getsize() const override {return sz;}
    bool ended() {return pos+1 >= sz;}
    const valms& getnext() const override
    {
        if (++pos < howmanycomputed)
            return *totality[pos];

        valms res;

        if (pos >= sz)
        {
            std::cout << "Indexing beyond size in setitrchoicefunction\n";
            valms w;
            w.t = mtbool;
            w.v.bv = false;
            res = w;
            return res;
        }


        currentset = new setitr(currentchoice);
        owned_totality.resize(pos+1);
        owned_totality[pos].t = mttuple;
        owned_totality[pos].seti = make_setitr<setitr>(std::move(currentchoice));
        size_t index = 0;
        if (++(currentchoice[index].v.iv) >= respectivesizes[index])
        {
            currentchoice[index].v.iv = respectivesizes[index] > 0 ? 0 : -1;
            while (++index < numberoftuples && ++(currentchoice[index].v.iv) >= respectivesizes[index])
            {
                currentchoice[index].v.iv = respectivesizes[index] > 0 ? 0 : -1;
            }
        }
        howmanycomputed = pos+1;
        totality[pos] = &owned_totality[pos];
        return *totality[pos];
    }

    setitrchoicefunctions2(const setitr& setin) : supersetitr{setin}
    {
        t = mttuple;
        numberoftuples = supersetitr.getsize();
        currentchoice.resize(numberoftuples);
        respectivesizes.resize(numberoftuples);
        auto itr = supersetitr.getitrpos(false);
        size_t i = 0;
        sz = 1;
        while (!itr.ended())
        {
            auto v = itr.getnext();
            respectivesizes[i] = v.seti->getsize();
            sz *= respectivesizes[i] > 0 ? respectivesizes[i] : 1;
            currentchoice[i].t = mtdiscrete;
            if (respectivesizes[i] == 0)
                currentchoice[i++].v.iv = -1;
            else
                currentchoice[i++].v.iv = 0;
        }
        sizecomputed = true;
        reset();
    }
    ~setitrchoicefunctions2() {}

};

class setitrmaps : public setitr
{
protected:
    VERTEX_t tosize;
    VERTEX_t fromsize;
    size_t sz;
    mutable size_t howmanycomputed = 0;
    mutable setitr* currentset = {};
    mutable std::vector<valms> currentchoice {};
public:
    void reset() const override {pos = -1;}
    size_t getsize() const override {return sz;}
    bool ended() {return pos+1 >= sz;}
    const valms& getnext() const override
    {
        if (++pos < howmanycomputed)
            return *totality[pos];

        valms res;

        if (pos >= sz)
        {
            std::cout << "Indexing beyond size in setitrmaps\n";
            valms w;
            w.t = mtbool;
            w.v.bv = false;
            res = w;
            return res;
        }
        currentset = new setitr(currentchoice);
        owned_totality.resize(pos+1);
        owned_totality[pos].t = mttuple;
        owned_totality[pos].seti = make_setitr<setitr>(std::move(currentchoice));

        size_t index = 0;
        if (++(currentchoice[index].v.iv) >= tosize)
        {
            currentchoice[index].v.iv = 0;
            while (++index < fromsize && ++(currentchoice[index].v.iv) >= tosize)
            {
                currentchoice[index].v.iv = 0;
            }
        }
        howmanycomputed = pos+1;
        totality[pos] = &owned_totality[pos];
        return *totality[pos];
    }

    setitrmaps(VERTEX_t fromsizein, VERTEX_t tosizein) : fromsize(fromsizein), tosize(tosizein)
    {
        t = mttuple;
        currentchoice.resize(fromsize);
        sz = pow(tosize,fromsize);
        sizecomputed = true;
        for (VERTEX_t i = 0; i < fromsize; ++i)
        {
            currentchoice[i].t = mtdiscrete;
            currentchoice[i].v.iv = 0;
        }
        reset();
    }
    ~setitrmaps() {}

};


class setitrsizedsubset : public setitr
{
private:
    SETITR_ptr superset_ = nullptr; // Non-null when drawing elements from an arbitrary parent set
    size_t n_ = 0;                  // Parent set size (or universe size)
    size_t k_ = 0;                  // Target subset size
    size_t num_words_ = 0;          // ceil(n_ / 64)

    // State for n_ <= 64 (single-register Gosper's hack)
    mutable uint64_t curr_mask_ = 0;
    uint64_t limit_mask_ = 0;

    // State for n_ > 64 (combinatorial index cursor)
    mutable std::vector<size_t> chosen_;

    // Reusable output slot
    mutable valms curr_val_;
    setitrint* curr_bitset_ = nullptr; // Used only when superset_ == nullptr
    mutable bool done_ = true;

    static size_t compute_nchoosek(size_t n, size_t k) noexcept {
        if (k > n) return 0;
        if (k == 0 || k == n) return 1;
        if (k > n - k) k = n - k;
        size_t res = 1;
        for (size_t i = 1; i <= k; ++i) {
            res = res * (n - k + i) / i;
        }
        return res;
    }

    void init_reusable_slot() {
        curr_val_ = valms{};
        curr_val_.t = measuretype::mtset;
        if (!superset_) {
            auto bs = make_setitr<setitrint>(n_);
            curr_bitset_ = static_cast<setitrint*>(raw_ptr(bs));
            curr_val_.seti = std::move(bs);
        } else {
            curr_bitset_ = nullptr;
        }
    }

    // Builds the subset of actual parent elements when `superset_ != nullptr`
    void build_parent_subset() const {
        superset_->compute();

        std::vector<valms> elems;
        elems.reserve(k_);

        if (n_ <= 64) {
            uint64_t word = curr_mask_;
            while (word != 0) {
                const unsigned idx = std::countr_zero(word);
                elems.push_back(*superset_->totality[idx]);
                word &= (word - 1);
            }
        } else {
            for (size_t i = 0; i < k_; ++i) {
                elems.push_back(*superset_->totality[chosen_[i]]);
            }
        }

        curr_val_ = valms{};
        curr_val_.t = measuretype::mtset;
        curr_val_.seti = make_setitr<setitr>(std::move(elems));
    }

    void sync_bitset_from_chosen() const noexcept {
        if (!curr_bitset_) return;
        uint64_t* __restrict words = curr_bitset_->mutable_words();
        std::fill_n(words, num_words_, 0ULL);
        for (size_t i = 0; i < k_; ++i) {
            const size_t elem = chosen_[i];
            words[elem >> 6] |= (1ULL << (elem & 63));
        }
        curr_bitset_->invalidate();
    }

public:
    // 1. Constructor for integer universe {0, ..., n - 1}
    setitrsizedsubset(size_t n, size_t k)
        : superset_(nullptr),
          n_(n),
          k_(k),
          num_words_((n + 63) / 64),
          limit_mask_((n == 0 || n > 64) ? 0ULL : (n == 64 ? ~0ULL : ((1ULL << n) - 1)))
    {
        t = measuretype::mtset;
        sz = compute_nchoosek(n_, k_);
        sizecomputed = true;

        init_reusable_slot();
        if (n_ > 64 && k_ <= n_) {
            chosen_.resize(k_);
        }
        reset();
    }

    // 2. Constructor taking an arbitrary parent `setitr` and subset size `k`
    setitrsizedsubset(SETITR_ptr parentset, size_t k)
        : superset_(std::move(parentset)),
          n_(superset_ ? superset_->getsize() : 0),
          k_(k),
          num_words_((n_ + 63) / 64),
          limit_mask_((n_ == 0 || n_ > 64) ? 0ULL : (n_ == 64 ? ~0ULL : ((1ULL << n_) - 1)))
    {
        t = measuretype::mtset;
        sz = compute_nchoosek(n_, k_);
        sizecomputed = true;

        init_reusable_slot();
        if (n_ > 64 && k_ <= n_) {
            chosen_.resize(k_);
        }
        reset();
    }

    // Copy constructor: clones `superset_` (if any) and re-initializes `curr_val_`
    setitrsizedsubset(const setitrsizedsubset& other)
        : setitr(other),
          superset_(other.superset_ ? other.superset_->clone() : nullptr),
          n_(other.n_),
          k_(other.k_),
          num_words_(other.num_words_),
          curr_mask_(other.curr_mask_),
          limit_mask_(other.limit_mask_),
          chosen_(other.chosen_),
          done_(other.done_)
    {
        totality.clear();
        owned_totality.clear();
        computed = false;

        init_reusable_slot();
        if (!done_) {
            if (superset_) {
                build_parent_subset();
            } else if (curr_bitset_) {
                if (n_ <= 64 && num_words_ > 0) {
                    curr_bitset_->mutable_words()[0] = curr_mask_;
                    curr_bitset_->invalidate();
                } else {
                    sync_bitset_from_chosen();
                }
            }
        }
    }

    setitrsizedsubset(setitrsizedsubset&&) noexcept = default;
    setitrsizedsubset& operator=(setitrsizedsubset&&) noexcept = default;

    SETITR_ptr clone() const override {
        return make_setitr<setitrsizedsubset>(*this); // Note: make_setitr<setitrsizedsubset>(*this)
    }

    size_t getsize() const override {
        return sz;
    }

    bool ended() const override {
        return done_;
    }

    void reset() const override {
        pos = -1;
        if (k_ > n_) {
            done_ = true;
            return;
        }

        done_ = false;
        if (n_ <= 64) {
            curr_mask_ = (k_ == 0) ? 0ULL : (k_ == 64 ? ~0ULL : ((1ULL << k_) - 1));
            if (!superset_ && curr_bitset_ && num_words_ > 0) {
                curr_bitset_->mutable_words()[0] = curr_mask_;
                curr_bitset_->invalidate();
            }
        } else {
            for (size_t i = 0; i < k_; ++i) {
                chosen_[i] = i;
            }
            if (!superset_) {
                sync_bitset_from_chosen();
            }
        }
    }

    const valms& getnext() const override {
        if (done_) {
            std::cout << "indexing beyond sized subset iterator\n";
            return FALSE_VALMS;
        }

        ++pos;

        // Fast path: n_ <= 64 (single-register Gosper's hack)
        if (n_ <= 64) {
            if (pos > 0) {
                if (k_ == 0 || k_ == 64) {
                    done_ = true;
                    return FALSE_VALMS;
                }
                const uint64_t c = curr_mask_ & -curr_mask_;
                const uint64_t r = curr_mask_ + c;
                if (r == 0) {
                    done_ = true;
                    return FALSE_VALMS;
                }
                curr_mask_ = (((r ^ curr_mask_) >> 2) / c) | r;
                if (curr_mask_ == 0 || curr_mask_ > limit_mask_) {
                    done_ = true;
                    return FALSE_VALMS;
                }
                if (!superset_) {
                    curr_bitset_->mutable_words()[0] = curr_mask_;
                    curr_bitset_->invalidate();
                }
            }

            if (superset_) {
                build_parent_subset();
            }

            // Pre-check whether another subset follows so ended() is accurate
            if (k_ == 0 || k_ == 64) {
                done_ = true;
            } else {
                const uint64_t c = curr_mask_ & -curr_mask_;
                const uint64_t r = curr_mask_ + c;
                const uint64_t next_m = (r == 0) ? 0ULL : ((((r ^ curr_mask_) >> 2) / c) | r);
                if (next_m == 0 || next_m > limit_mask_) {
                    done_ = true;
                }
            }
            return curr_val_;
        }

        // Multi-word path: n_ > 64
        if (pos > 0) {
            if (k_ == 0) {
                done_ = true;
                return FALSE_VALMS;
            }

            size_t i = k_;
            while (i > 0 && chosen_[i - 1] == n_ - k_ + (i - 1)) {
                --i;
            }
            if (i == 0) {
                done_ = true;
                return FALSE_VALMS;
            }

            --i;
            if (!superset_) {
                uint64_t* __restrict words = curr_bitset_->mutable_words();
                for (size_t j = i; j < k_; ++j) {
                    const size_t old_elem = chosen_[j];
                    words[old_elem >> 6] &= ~(1ULL << (old_elem & 63));
                }
                ++chosen_[i];
                words[chosen_[i] >> 6] |= (1ULL << (chosen_[i] & 63));
                for (size_t j = i + 1; j < k_; ++j) {
                    chosen_[j] = chosen_[j - 1] + 1;
                    words[chosen_[j] >> 6] |= (1ULL << (chosen_[j] & 63));
                }
                curr_bitset_->invalidate();
            } else {
                ++chosen_[i];
                for (size_t j = i + 1; j < k_; ++j) {
                    chosen_[j] = chosen_[j - 1] + 1;
                }
            }
        }

        if (superset_) {
            build_parent_subset();
        }

        if (k_ == 0 || chosen_[0] == n_ - k_) {
            done_ = true;
        }
        return curr_val_;
    }

    void compute() const override {
        if (computed) return;
        totality.clear();
        owned_totality.clear();
        owned_totality.reserve(sz);
        totality.reserve(sz);

        reset();
        while (!ended()) {
            valms& slot = owned_totality.emplace_back(getnext());
            totality.push_back(&slot);
        }
        computed = true;
        pos = -1;
    }
};


class setitrpartition : public setitr
{
private:
    SETITR_ptr superset_;
    size_t n_ = 0;
    bool is_int_superset_ = false;
    size_t bitset_universe_ = 0;

    // Restricted Growth String (RGS) state:
    // a_[i] = block index of element i; b_[i] = max(a_[0 .. i-1])
    mutable std::vector<uint32_t> a_;
    mutable std::vector<uint32_t> b_;
    mutable valms curr_val_;
    mutable bool done_ = false;

    static size_t compute_bell_number(size_t n) noexcept {
        if (n == 0) return 1;
        std::vector<size_t> row(n, 0);
        row[0] = 1;
        for (size_t i = 1; i < n; ++i) {
            size_t prev_diag = row[0];
            row[0] = row[i - 1];
            for (size_t j = 1; j <= i; ++j) {
                const size_t next_diag = row[j];
                row[j] = row[j - 1] + prev_diag;
                prev_diag = next_diag;
            }
        }
        return row[n - 1];
    }

    void init_metadata() {
        t = measuretype::mtset;
        if (!superset_) {
            n_ = 0;
            sz = 1; // B_0 = 1 (empty partition)
            sizecomputed = true;
            return;
        }

        n_ = superset_->getsize();
        sz = compute_bell_number(n_);
        sizecomputed = true;

        if (const auto* bs = dynamic_cast<const abstractsetitrint*>(raw_ptr(superset_))) {
            is_int_superset_ = true;
            bitset_universe_ = bs->sz_parentset;
        } else {
            is_int_superset_ = false;
            bitset_universe_ = 0;
        }

        a_.assign(n_, 0);
        b_.assign(n_, 0);
    }

    void build_current_partition() const {
        curr_val_ = valms{};
        curr_val_.t = measuretype::mtset;

        if (n_ == 0) {
            // Empty partition: {} (a set containing 0 blocks)
            curr_val_.seti = make_setitr<setitr>();
            return;
        }

        const uint32_t num_blocks = std::max(b_[n_ - 1], a_[n_ - 1]) + 1;
        superset_->compute();

        if (is_int_superset_) {
            // Fast path: each block is a bit-packed `setitrint`
            std::vector<valms> blocks(num_blocks);
            std::vector<setitrint*> block_ptrs(num_blocks, nullptr);

            for (uint32_t blk = 0; blk < num_blocks; ++blk) {
                blocks[blk].t = measuretype::mtset;
                auto bs = make_setitr<setitrint>(bitset_universe_);
                block_ptrs[blk] = static_cast<setitrint*>(raw_ptr(bs));
                blocks[blk].seti = std::move(bs);
            }

            for (size_t elem = 0; elem < n_; ++elem) {
                const size_t actual_val = static_cast<size_t>(superset_->totality[elem]->v.iv);
                uint64_t* words = block_ptrs[a_[elem]]->mutable_words();
                words[actual_val >> 6] |= (1ULL << (actual_val & 63));
            }

            for (uint32_t blk = 0; blk < num_blocks; ++blk) {
                block_ptrs[blk]->invalidate();
            }

            curr_val_.seti = make_setitr<setitr>(std::move(blocks));
        } else {
            // General path: each block is a `setitr` owning copies of its assigned `valms` elements
            std::vector<std::vector<valms>> block_elems(num_blocks);
            for (size_t elem = 0; elem < n_; ++elem) {
                block_elems[a_[elem]].push_back(*superset_->totality[elem]);
            }

            std::vector<valms> blocks(num_blocks);
            for (uint32_t blk = 0; blk < num_blocks; ++blk) {
                blocks[blk].t = measuretype::mtset;
                blocks[blk].seti = make_setitr<setitr>(std::move(block_elems[blk]));
            }

            curr_val_.seti = make_setitr<setitr>(std::move(blocks));
        }
    }

public:
    explicit setitrpartition(SETITR_ptr supersetin)
        : superset_(std::move(supersetin))
    {
        init_metadata();
        reset();
    }

    // Convenience constructor for partitioning {0, 1, ..., n - 1} directly
    explicit setitrpartition(size_t n)
        : setitrpartition([n]() {
              auto bs = make_setitr<setitrint>(n);
              auto* raw_bs = static_cast<setitrint*>(raw_ptr(bs));
              uint64_t* words = raw_bs->mutable_words();
              for (size_t i = 0; i < n; ++i) {
                  words[i >> 6] |= (1ULL << (i & 63));
              }
              raw_bs->invalidate();
              return bs;
          }()) {}

    // Copy constructor: deep-clones `superset_` and rebinds `totality`
    setitrpartition(const setitrpartition& other)
        : setitr(other),
          superset_(other.superset_ ? other.superset_->clone() : nullptr),
          n_(other.n_),
          is_int_superset_(other.is_int_superset_),
          bitset_universe_(other.bitset_universe_),
          a_(other.a_),
          b_(other.b_),
          curr_val_(other.curr_val_),
          done_(other.done_)
    {
        totality.clear();
        if (!owned_totality.empty()) {
            totality.reserve(owned_totality.size());
            for (valms& item : owned_totality) {
                totality.push_back(&item);
            }
        } else {
            computed = false;
        }
    }

    setitrpartition(setitrpartition&&) noexcept = default;
    setitrpartition& operator=(setitrpartition&&) noexcept = default;

    SETITR_ptr clone() const override {
        return make_setitr<setitrpartition>(*this);
    }

    size_t getsize() const override {
        return sz;
    }

    bool ended() const override {
        return done_;
    }

    void reset() const override {
        pos = -1;
        done_ = false;
        std::fill(a_.begin(), a_.end(), 0U);
        std::fill(b_.begin(), b_.end(), 0U);
    }

    const valms& getnext() const override {
        if (done_) {
            std::cout << "indexing beyond set partition iterator\n";
            return FALSE_VALMS;
        }

        ++pos;
        build_current_partition();

        if (n_ == 0) {
            done_ = true;
            return curr_val_;
        }

        // Advance RGS cursor to the next partition (Hutchinson / Knuth Algorithm H)
        size_t i = n_ - 1;
        while (i > 0 && a_[i] > b_[i]) {
            --i;
        }

        if (i == 0) {
            done_ = true; // Current partition was the final partition {{x_0}, ..., {x_{n-1}}}
        } else {
            ++a_[i];
            const uint32_t new_max = std::max(b_[i], a_[i]);
            for (size_t j = i + 1; j < n_; ++j) {
                a_[j] = 0;
                b_[j] = new_max;
            }
        }

        return curr_val_;
    }

    void compute() const override {
        if (computed) return;
        totality.clear();
        owned_totality.clear();
        owned_totality.reserve(sz);
        totality.reserve(sz);

        reset();
        while (!ended()) {
            valms& slot = owned_totality.emplace_back(getnext());
            totality.push_back(&slot);
        }
        computed = true;
        pos = -1;
    }
};


/** From Google Gemini
 * Recursive backtracking function to partition the set.
 * @param elements The initial full set of elements.
 * @param index The current element index being processed.
 * @param targetPartitions The exact number of subsets required (n).
 * @param currentPartitions The active structure holding the subsets.
 */
inline void getnPartitions(const size_t setsize,
                   size_t index,
                   size_t targetPartitions,
                   std::vector<std::vector<size_t>>& currentPartitions,
                   std::vector<std::vector<std::vector<size_t>>>& nPartitions) {

    size_t remainingElements = setsize - index;
    size_t currentSize = currentPartitions.size();

    // Pruning 1: If remaining elements aren't enough to reach target partitions
    if (currentSize + remainingElements < targetPartitions) return;

    // Pruning 2: If we have already exceeded the target number of partitions
    if (currentSize > targetPartitions) return;

    // Base Case: All elements are assigned
    if (index == setsize) {
        if (currentSize == targetPartitions) {
            nPartitions.push_back(currentPartitions);
        }
        return;
    }

    // Choice 1: Add the element to each of the existing subsets
    for (size_t i = 0; i < currentSize; ++i) {
        currentPartitions[i].push_back(index);
        getnPartitions(setsize, index + 1, targetPartitions, currentPartitions, nPartitions);
        currentPartitions[i].pop_back(); // Backtrack
    }

    // Choice 2: Add the element to a brand new subset
    if (currentSize < targetPartitions)
    {
        std::vector<size_t> singleton {index};
        currentPartitions.push_back(singleton);
        getnPartitions(setsize, index + 1, targetPartitions, currentPartitions, nPartitions);
        currentPartitions.pop_back(); // Backtrack
    }
}

class setitrkpartition : public setitr
{
private:
    SETITR_ptr superset_;
    size_t n_ = 0;
    size_t k_ = 0;
    bool is_int_superset_ = false;
    size_t bitset_universe_ = 0;

    mutable std::vector<uint32_t> a_;
    mutable std::vector<uint32_t> b_;
    mutable valms curr_val_;
    mutable bool done_ = true;

    // Stirling number of the second kind S(n, k): partitions of n items into k non-empty blocks
    static size_t compute_stirling2(size_t n, size_t k) noexcept {
        if (k > n) return 0;
        if (n == 0 && k == 0) return 1;
        if (k == 0 || n == 0) return 0;
        if (k == 1 || k == n) return 1;

        std::vector<size_t> dp(k + 1, 0);
        dp[1] = 1;
        for (size_t i = 2; i <= n; ++i) {
            const size_t max_j = std::min(i, k);
            for (size_t j = max_j; j >= 1; --j) {
                dp[j] = j * dp[j] + dp[j - 1];
            }
        }
        return dp[k];
    }

    void init_metadata() {
        t = measuretype::mtset;
        n_ = superset_ ? superset_->getsize() : 0;
        sz = compute_stirling2(n_, k_);
        sizecomputed = true;

        if (superset_) {
            if (const auto* bs = dynamic_cast<const abstractsetitrint*>(raw_ptr(superset_))) {
                is_int_superset_ = true;
                bitset_universe_ = bs->sz_parentset;
            }
        }

        if (sz > 0 && n_ > 0) {
            a_.resize(n_, 0);
            b_.resize(n_, 0);
        }
    }

    void build_current_partition() const {
        curr_val_ = valms{};
        curr_val_.t = measuretype::mtset;

        if (n_ == 0 && k_ == 0) {
            curr_val_.seti = make_setitr<setitr>(); // 1 empty partition {}
            return;
        }

        superset_->compute();

        if (is_int_superset_) {
            std::vector<valms> blocks(k_);
            std::vector<setitrint*> block_ptrs(k_, nullptr);

            for (size_t blk = 0; blk < k_; ++blk) {
                blocks[blk].t = measuretype::mtset;
                auto bs = make_setitr<setitrint>(bitset_universe_);
                block_ptrs[blk] = static_cast<setitrint*>(raw_ptr(bs));
                blocks[blk].seti = std::move(bs);
            }

            for (size_t elem = 0; elem < n_; ++elem) {
                const size_t actual_val = static_cast<size_t>(superset_->totality[elem]->v.iv);
                uint64_t* words = block_ptrs[a_[elem]]->mutable_words();
                words[actual_val >> 6] |= (1ULL << (actual_val & 63));
            }

            for (size_t blk = 0; blk < k_; ++blk) {
                block_ptrs[blk]->invalidate();
            }

            curr_val_.seti = make_setitr<setitr>(std::move(blocks));
        } else {
            std::vector<std::vector<valms>> block_elems(k_);
            for (size_t elem = 0; elem < n_; ++elem) {
                block_elems[a_[elem]].push_back(*superset_->totality[elem]);
            }

            std::vector<valms> blocks(k_);
            for (size_t blk = 0; blk < k_; ++blk) {
                blocks[blk].t = measuretype::mtset;
                blocks[blk].seti = make_setitr<setitr>(std::move(block_elems[blk]));
            }

            curr_val_.seti = make_setitr<setitr>(std::move(blocks));
        }
    }

public:
    setitrkpartition(SETITR_ptr supersetin, size_t k)
        : superset_(std::move(supersetin)), k_(k)
    {
        init_metadata();
        reset();
    }

    // Convenience constructor for k-partitions of {0, 1, ..., n - 1}
    setitrkpartition(size_t n, size_t k)
        : setitrkpartition([n]() {
              auto bs = make_setitr<setitrint>(n);
              auto* raw_bs = static_cast<setitrint*>(raw_ptr(bs));
              uint64_t* words = raw_bs->mutable_words();
              for (size_t i = 0; i < n; ++i) {
                  words[i >> 6] |= (1ULL << (i & 63));
              }
              raw_bs->invalidate();
              return bs;
          }(), k) {}

    setitrkpartition(const setitrkpartition& other)
        : setitr(other),
          superset_(other.superset_ ? other.superset_->clone() : nullptr),
          n_(other.n_),
          k_(other.k_),
          is_int_superset_(other.is_int_superset_),
          bitset_universe_(other.bitset_universe_),
          a_(other.a_),
          b_(other.b_),
          curr_val_(other.curr_val_),
          done_(other.done_)
    {
        totality.clear();
        if (!owned_totality.empty()) {
            totality.reserve(owned_totality.size());
            for (valms& item : owned_totality) {
                totality.push_back(&item);
            }
        } else {
            computed = false;
        }
    }

    setitrkpartition(setitrkpartition&&) noexcept = default;
    setitrkpartition& operator=(setitrkpartition&&) noexcept = default;

    SETITR_ptr clone() const override {
        return make_setitr<setitrkpartition>(*this);
    }

    size_t getsize() const override {
        return sz;
    }

    bool ended() const override {
        return done_;
    }

    void reset() const override {
        pos = -1;
        if (sz == 0) {
            done_ = true;
            return;
        }

        done_ = false;
        if (n_ == 0) {
            return;
        }

        // First k-partition: {0..n-k} in block 0, then singletons {n-k+1}, ..., {n-1} in blocks 1..k-1
        const size_t first_tail = n_ - k_ + 1;
        for (size_t i = 0; i < first_tail; ++i) {
            a_[i] = 0;
            b_[i] = 0;
        }
        for (size_t i = first_tail; i < n_; ++i) {
            const uint32_t blk = static_cast<uint32_t>(i - first_tail + 1);
            a_[i] = blk;
            b_[i] = blk - 1;
        }
    }

    const valms& getnext() const override {
        if (done_) {
            std::cout << "indexing beyond k-partition iterator\n";
            return FALSE_VALMS;
        }

        ++pos;
        build_current_partition();

        if (n_ == 0 || k_ <= 1 || k_ == n_) {
            done_ = true; // Only 1 valid k-partition exists in these boundary cases
            return curr_val_;
        }

        // Advance RGS to next k-partition:
        // Find rightmost `i` where a_[i] can increment (a_[i] <= b_[i] and a_[i] + 1 < k_)
        // AND enough positions remain after `i` to open all remaining blocks up to k_ - 1.
        size_t i = n_ - 1;
        while (i > 0) {
            const uint32_t next_val = a_[i] + 1;
            const uint32_t new_max = std::max(b_[i], next_val);
            const size_t rem_positions = (n_ - 1) - i;
            const size_t needed_blocks = (k_ - 1) - new_max;

            if (next_val <= b_[i] + 1 && next_val < k_ && rem_positions >= needed_blocks) {
                break;
            }
            --i;
        }

        if (i == 0) {
            done_ = true; // Reached final k-partition {{x_0}, ..., {x_{k-2}}, {x_{k-1}..x_{n-1}}}
        } else {
            ++a_[i];
            uint32_t cur_max = std::max(b_[i], a_[i]);
            const size_t needed_blocks = (k_ - 1) - cur_max;
            const size_t tail_start = n_ - needed_blocks;

            for (size_t j = i + 1; j < tail_start; ++j) {
                a_[j] = 0;
                b_[j] = cur_max;
            }
            for (size_t j = tail_start; j < n_; ++j) {
                b_[j] = cur_max;
                ++cur_max;
                a_[j] = cur_max;
            }
        }
        // owned_totality.emplace_back(curr_val_);
        // totality.push_back(&owned_totality.back());

        return curr_val_;
    }

    void compute() const override {
        if (computed) return;
        totality.clear();
        owned_totality.clear();
        owned_totality.reserve(sz);
        totality.reserve(sz);

        reset();
        while (!ended()) {
            // getnext();
            valms& slot = owned_totality.emplace_back(getnext());
            totality.push_back(&slot);
        }
        computed = true;
        pos = -1;
    }
};



#endif //FLAGCALC_SETITR_DERIVED2_H