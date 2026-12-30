//
// Created by peter on 2026-12-25.
//

#ifndef FLAGCALC_SETITR_DERIVED1_H
#define FLAGCALC_SETITR_DERIVED1_H

#include "setitr_derived0.h"

class setitrtupleappend : public setitr {
public:
    const std::vector< const setitr* > tuples;
    public:
    size_t getsize() const override
    {
        size_t temp = 0;
        for (auto t : tuples)
            temp+=t->getsize();
        sz = temp;
        sizecomputed = true;
        return sz;
    }
    void compute() const override
    {
        if (computed)
            return;
        totality.clear();
        for (auto t : tuples)
        {
            auto itr = t->getitrpos(false);
            while (!itr.ended())
            {
                totality.push_back(&itr.getnext());
            }
        }
        computed = true;
        reset();

    }
    setitrtupleappend( const std::vector< const setitr* >& tuplesin)
        : setitr(), tuples{tuplesin}
    {
        reset();
    }
};

template<bool Dupe>
class setitrunion : public setitr
{
    std::vector< const setitr* > sets;
    public:
    size_t getsize() const override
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
    void compute() const override
    {
        if (computed)
            return;
        std::vector< const valms* >* vec {};
        std::vector< const valms* > temp {};
        if constexpr (Dupe)
            vec = &totality;
        else
            vec = &temp;
        for (auto s : sets)
        {
            auto itr = s->getitrpos(false);
            while (!itr.ended())
            {
                vec->push_back(&itr.getnext());
            }
        }
        if constexpr (!Dupe)
        {
            totality.clear();
            for (auto t : temp)
            {
                bool match = false;
                for (auto s : totality)
                    if (mtareequalgenerous(*s,*t))
                    {
                        match = true;
                        break;
                    }
                if (!match)
                    totality.push_back(t);
            }
        }
        sz = totality.size();
        sizecomputed = true;
        computed = true;
        reset();
    }

    setitrunion( std::vector< const setitr* >& setsin ) : setitr(), sets{setsin}
    {
        reset();
    };

    setitrunion(const setitrunion& other)
    : setitr(other)
    {
        sets.reserve(other.sets.size());
        for (const auto& s : other.sets) {
            sets.push_back(s ? s->clone() : nullptr);
        }

        // Prevent `totality` from holding dangling pointers into `other.owned_totality`
        totality.clear();
        if (!owned_totality.empty()) {
            totality.reserve(owned_totality.size());
            for (valms& item : owned_totality) {
                totality.push_back(&item);
            }
        } else {
            computed = false;
            sizecomputed = false;
            sz = 0;
        }
    }

    setitrunion(setitrunion&&) noexcept = default;
    setitrunion& operator=(setitrunion&&) noexcept = default;

    SETITR_ptr clone() const override
    {
        return make_setitr<setitrunion>(*this);
    }
};

class setitrintersection : public setitr
{
public:
    std::vector< const setitr* > sets;
    setitrintersection( std::vector<const setitr*>& setsin ) : setitr(), sets{setsin}
    {
        reset();
    }
    size_t getsize() const override
    {
        if (!sizecomputed) {
            if (!computed)
                compute();
            sz = totality.size();
            sizecomputed = true;
        }
        return sz;
    }

    void compute() const override
    {
        if (sets.empty()) {
            totality.clear();
            computed = true;
            sz = 0;
            sizecomputed = true;
            return;
        }

        // 1. Order sets from smallest to largest; abort immediately if any set is empty
        std::vector<size_t> order(sets.size());
        std::iota(order.begin(), order.end(), 0);

        for (size_t idx : order) {
            if (!sets[idx] || sets[idx]->getsize() == 0) {
                totality.clear();
                computed = true;
                sz = 0;
                sizecomputed = true;
                return;
            }
        }

        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return sets[a]->getsize() < sets[b]->getsize();
        });

        // 2. Seed deduplicated candidates from the smallest set (pointers only, zero clones)
        const setitr* smallest = sets[order[0]];
        smallest->compute();

        std::vector<const valms*> candidates;
        candidates.reserve(smallest->getsize());

        auto itr0 = smallest->getitrpos(false);
        while (!itr0.ended()) {
            const valms& v = itr0.getnext();
            bool dup = false;
            for (const valms* c : candidates) {
                if (mtareequalgenerous(*c, v)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                candidates.push_back(&v);
            }
        }

        // 3. Filter candidates against remaining sets (smallest -> largest)
        for (size_t step = 1; step < order.size() && !candidates.empty(); ++step) {
            const setitr* next_set = sets[order[step]];

            // O(1) bit-test fast path if `next_set` is a bitset (`setitrint`)
            if (const auto* bitset = dynamic_cast<const abstractsetitrint*>(next_set)) {
                size_t idx = 0;
                while (idx < candidates.size()) {
                    if (!bitset->iselt(*candidates[idx])) {
                        candidates[idx] = candidates.back();
                        candidates.pop_back();
                    } else {
                        ++idx;
                    }
                }
                continue;
            }

            // General set path: materialize `next_set` once and scan its totality
            next_set->compute();
            std::vector<const valms*> other_elems;
            other_elems.reserve(next_set->getsize());
            auto itrj = next_set->getitrpos(false);
            while (!itrj.ended()) {
                other_elems.push_back(&itrj.getnext());
            }

            size_t idx = 0;
            while (idx < candidates.size()) {
                bool found = false;
                for (const valms* elem : other_elems) {
                    if (mtareequalgenerous(*candidates[idx], *elem)) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    candidates[idx] = candidates.back();
                    candidates.pop_back();
                } else {
                    ++idx;
                }
            }
        }

        // 4. Materialize final owned valms vector only for the surviving intersection elements
        // std::vector<valms> owned_res;
        totality.reserve(candidates.size());
        for (const valms* c : candidates) {
            totality.push_back(c); // Clones only the final survivors so `smallest` can be freed safely
        }
        computed = true;
        sz = totality.size();
        sizecomputed = true;
        reset();
    }

    setitrintersection(const setitrintersection& other)
        : setitr(other)
    {
        sets.reserve(other.sets.size());
        for (const auto& s : other.sets) {
            sets.push_back(s ? s->clone() : nullptr);
        }

        // Prevent `totality` from holding dangling pointers into `other.owned_totality`
        totality.clear();
        if (!owned_totality.empty()) {
            totality.reserve(owned_totality.size());
            for (valms& item : owned_totality) {
                totality.push_back(&item);
            }
        } else {
            computed = false;
            sizecomputed = false;
            sz = 0;
        }
    }

    setitrintersection(setitrintersection&&) noexcept = default;
    setitrintersection& operator=(setitrintersection&&) noexcept = default;


    SETITR_ptr clone() const override
    {
        return make_setitr<setitrintersection>(*this);
    }

};

class setitrsetminus : public setitr
{
public:
    const setitr* left;
    const setitr* right;

    setitrsetminus(const setitr* lhs, const setitr* rhs)
        : left(std::move(lhs)), right(std::move(rhs))
    {
        t = mtset;
    }

    // Copy constructor: deep-clones both child iterators and rebinds owned_totality pointers
    setitrsetminus(const setitrsetminus& other)
        : setitr(other),
          left(other.left ? other.left->clone() : nullptr),
          right(other.right ? other.right->clone() : nullptr)
    {
        totality.clear();
        if (!owned_totality.empty()) {
            totality.reserve(owned_totality.size());
            for (valms& item : owned_totality) {
                totality.push_back(&item);
            }
        } else {
            computed = false;
            sizecomputed = false;
            sz = 0;
        }
    }

    setitrsetminus(setitrsetminus&&) noexcept = default;
    setitrsetminus& operator=(setitrsetminus&&) noexcept = default;

    SETITR_ptr clone() const override
    {
        return make_setitr<setitrsetminus>(*this);
    }

    void compute() const override
    {
        if (computed) {
            return;
        }

        totality.clear();
        owned_totality.clear();

        if (!left || left->getsize() == 0) {
            sz = 0;
            sizecomputed = true;
            computed = true;
            pos = -1;
            return;
        }

        // 1. Fast path: both sets are bit-packed (abstractsetitrint) -> O(W) bitwise AND-NOT
        const auto* lhs_bits = dynamic_cast<const abstractsetitrint*>(raw_ptr(left));
        const auto* rhs_bits = dynamic_cast<const abstractsetitrint*>(raw_ptr(right));

        if (lhs_bits && rhs_bits)
        {
            std::cerr << "Fast path: both sets are bit-packed but wasn't caught in getsetops" << std::endl;
        }

        // 2. General path: materialize right set once (or use O(1) bitset iselt if right is a bitset)
        std::vector<const valms*> rhs_elems;
        if (right && !rhs_bits) {
            right->compute();
            rhs_elems.reserve(right->getsize());
            auto ritr = right->getitrpos(false);
            while (!ritr.ended()) {
                rhs_elems.push_back(&ritr.getnext());
            }
        }

        left->compute();
        owned_totality.reserve(left->getsize());
        totality.reserve(left->getsize());

        auto litr = left->getitrpos(false);
        while (!litr.ended()) {
            const valms& cand = litr.getnext();

            // Check if `cand` is in `right`
            bool in_rhs = false;
            if (rhs_bits) {
                in_rhs = rhs_bits->iselt(cand); // O(1) bit test when only RHS is a bitset
            } else {
                for (const valms* re : rhs_elems) {
                    if (mtareequalgenerous(cand, *re)) {
                        in_rhs = true;
                        break;
                    }
                }
            }
            if (in_rhs) {
                continue;
            }

            // Deduplicate against already-kept elements of `left`
            bool dup = false;
            for (const valms* kept : totality) {
                if (mtareequalgenerous(*kept, cand)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                valms& slot = owned_totality.emplace_back(cand);
                totality.push_back(&slot);
            }
        }

        sz = owned_totality.size();
        sizecomputed = true;
        computed = true;
        pos = -1;
    }

    bool iselt(const valms& v) const override
    {
        if (!left) {
            return false;
        }
        if (computed) {
            return setitr::iselt(v);
        }
        // O(1) short-circuit membership check without materializing the entire set difference!
        return left->iselt(v) && (!right || !right->iselt(v));
    }
};

class setitrsetxor : public setitr
{
public:
    std::vector<const setitr*> sets;

    explicit setitrsetxor(std::vector<const setitr*> setsin)
        : sets(std::move(setsin))
    {
        t = mtset;
    }

    // Copy constructor: deep-clones all child iterators and rebinds owned_totality pointers
    setitrsetxor(const setitrsetxor& other)
        : setitr(other)
    {
        sets.reserve(other.sets.size());
        for (const auto& s : other.sets) {
            sets.push_back(s ? s->clone() : nullptr);
        }

        totality.clear();
        if (!owned_totality.empty()) {
            totality.reserve(owned_totality.size());
            for (valms& item : owned_totality) {
                totality.push_back(&item);
            }
        } else {
            computed = false;
            sizecomputed = false;
            sz = 0;
        }
    }

    setitrsetxor(setitrsetxor&&) noexcept = default;
    setitrsetxor& operator=(setitrsetxor&&) noexcept = default;

    SETITR_ptr clone() const override
    {
        return make_setitr<setitrsetxor>(*this);
    }

    void compute() const override
    {
        if (computed) {
            return;
        }

        totality.clear();
        owned_totality.clear();

        if (sets.empty()) {
            sz = 0;
            sizecomputed = true;
            computed = true;
            pos = -1;
            return;
        }

        // 1. Check if all non-null inputs are bit-packed (`abstractsetitrint`)
        bool all_bitsets = true;
        size_t max_words = 0;
        for (const auto& s : sets) {
            if (!s) continue;
            const auto* bs = dynamic_cast<const abstractsetitrint*>(raw_ptr(s));
            if (!bs) {
                all_bitsets = false;
                break;
            }
            max_words = std::max(max_words, bs->num_words);
        }

        if (all_bitsets)
        {
            std::cerr << "Fast path: all sets are bit-packed but wasn't caught in getsetops" << std::endl;
        }

        // 2. General path: parity-toggle unique elements across all sets
        // Note: A set with duplicate internal representations is deduplicated per input set first.
        std::vector<const valms*> candidates;
        std::vector<uint8_t> odd_parity;

        for (const auto& s : sets) {
            if (!s || s->getsize() == 0) continue;
            s->compute();

            std::vector<const valms*> unique_in_s;
            unique_in_s.reserve(s->getsize());

            auto itr = s->getitrpos(false);
            while (!itr.ended()) {
                const valms& elem = itr.getnext();

                // Deduplicate within the current set `s` so duplicate entries in one set don't cancel out
                bool seen_in_s = false;
                for (const valms* u : unique_in_s) {
                    if (mtareequalgenerous(*u, elem)) {
                        seen_in_s = true;
                        break;
                    }
                }
                if (seen_in_s) continue;
                unique_in_s.push_back(&elem);

                // Toggle parity in global candidate list
                bool found = false;
                for (size_t idx = 0; idx < candidates.size(); ++idx) {
                    if (mtareequalgenerous(*candidates[idx], elem)) {
                        odd_parity[idx] ^= 1;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    candidates.push_back(&elem);
                    odd_parity.push_back(1);
                }
            }
        }

        size_t final_count = 0;
        for (uint8_t p : odd_parity) {
            final_count += p;
        }

        owned_totality.reserve(final_count);
        totality.reserve(final_count);

        for (size_t idx = 0; idx < candidates.size(); ++idx) {
            if (odd_parity[idx]) {
                valms& slot = owned_totality.emplace_back(*candidates[idx]);
                totality.push_back(&slot);
            }
        }

        sz = owned_totality.size();
        sizecomputed = true;
        computed = true;
        pos = -1;
    }

    bool iselt(const valms& v) const override
    {
        if (computed) {
            return setitr::iselt(v);
        }
        // An element belongs to the plural symmetric difference iff it appears in an ODD number of sets
        bool odd = false;
        for (const auto& s : sets) {
            if (s && s->iselt(v)) {
                odd = !odd;
            }
        }
        return odd;
    }
};



class setitrsubsegment : public setitr
{
public:
    const setitr* superset;
    size_t start, stop;
    // int cutoff;
private:
    mutable itrpos superitr;
public:
    setitrsubsegment(const setitr* supersetin, const size_t startin, const size_t stopin)
        : superset(std::move(supersetin)),
          start(startin),
          stop(stopin),
          superitr(superset ? superset->getitrpos(false) : itrpos{})
    {
        t = superset ? superset->t : mtset;
        const size_t super_sz = superset ? superset->getsize() : 0;

        if (start > super_sz) start = super_sz;
        if (stop > super_sz)  stop = super_sz;
        if (stop < start)     stop = start;

        sz = stop - start;
        sizecomputed = true;
        totality.reserve(sz);

        // Advance `superitr` to index `start` so the first `getnext()` reads element `start`
        for (size_t i = 0; i < start && !superitr.ended(); ++i) {
            (void)superitr.getnext();
        }
    }

    setitrsubsegment(const setitrsubsegment& other)
        : setitr(other),
          superset(other.superset ? other.superset->clone() : nullptr),
          start(other.start),
          stop(other.stop),
          superitr(superset ? superset->getitrpos(false) : itrpos{})
    {
        // Clear copied `totality` pointers (which pointed into `other.superset`) and re-seek `superitr`
        totality.clear();
        computed = false;
        pos = -1;

        for (size_t i = 0; i < start && !superitr.ended(); ++i) {
            (void)superitr.getnext();
        }
    }

    setitrsubsegment(setitrsubsegment&&) noexcept = default;
    setitrsubsegment& operator=(setitrsubsegment&&) noexcept = default;

    SETITR_ptr clone() const override
    {
        return make_setitr<setitrsubsegment>(*this);
    }

    size_t getsize() const override
    {
        return stop - start;
    }

    const valms& getnext() const override
    {
        if (ended()) {
            std::cout << "indexing beyond subsegment\n";
            return FALSE_VALMS;
        }

        ++pos;
        if (static_cast<size_t>(pos) < totality.size()) {
            return *totality[pos];
        }

        // Pull next element from `superitr` and cache its pointer (zero valms copy/clone!)
        const valms& elem = superitr.getnext();
        totality.push_back(&elem);
        if (totality.size() == (stop - start)) {
            computed = true;
        }
        return elem;
    }

    void reset() const override
    {
        pos = -1;
    }

    bool ended() const override
    {
        return (pos + 1) >= static_cast<LONGINT>(stop - start);
    }
};

class setitrreverse : public setitr
{
public:
    SETITR_ptr superset;

    explicit setitrreverse(SETITR_ptr supersetin)
        : superset(std::move(supersetin))
    {
        t = superset ? superset->t : mttuple;
        sz = superset ? superset->getsize() : 0;
        sizecomputed = true;
    }

    // Convenience overload if callers still pass an `itrpos`
    explicit setitrreverse(const itrpos& supersetin)
        : setitrreverse(supersetin.parent ? supersetin.parent->clone() : nullptr) {}

    setitrreverse(const setitrreverse& other)
        : setitr(other),
          superset(other.superset ? other.superset->clone() : nullptr)
    {
        // Clear copied `totality` pointers (which pointed into `other.superset`) so `compute()` rebinds them
        totality.clear();
        computed = false;
        pos = -1;
    }

    setitrreverse(setitrreverse&&) noexcept = default;
    setitrreverse& operator=(setitrreverse&&) noexcept = default;

    SETITR_ptr clone() const override
    {
        return make_setitr<setitrreverse>(*this);
    }

    size_t getsize() const override
    {
        return superset ? superset->getsize() : 0;
    }

    void compute() const override
    {
        if (computed) {
            return;
        }
        totality.clear();
        const size_t n = getsize();
        sz = n;
        sizecomputed = true;

        if (superset && n > 0) {
            totality.resize(n);
            auto itr = superset->getitrpos(false);
            for (size_t i = 0; i < n && !itr.ended(); ++i) {
                totality[n - i - 1] = &itr.getnext();
            }
        }
        computed = true;
        pos = -1;
    }

    const valms& getnext() const override
    {
        if (ended()) {
            std::cout << "indexing beyond reversed tuple\n";
            return FALSE_VALMS;
        }
        if (!computed) {
            compute();
        }
        ++pos;
        if (static_cast<size_t>(pos) < totality.size()) {
            return *totality[pos];
        }
        std::cout << "Error reversing tuple\n";
        return FALSE_VALMS;
    }

    void reset() const override
    {
        pos = -1;
    }

    bool ended() const override
    {
        return (pos + 1) >= static_cast<LONGINT>(getsize());
    }
};

#endif //FLAGCALC_SETITR_DERIVED1_H
