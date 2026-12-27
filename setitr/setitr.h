//
// Created by peter on 2026-12-25.
//

#ifndef FLAGCALC_SETITR_H
#define FLAGCALC_SETITR_H
#include "types/types.h"

class setitr;
class itrpos;

bool setsubseteq( itrpos& in1, itrpos& in2);
bool tupleeq( itrpos& in1, itrpos& in2);

using params = std::vector<valms>;

using namedparams = std::vector<std::pair<std::string,valms>>;


class setitr : public std::enable_shared_from_this<setitr> {
protected:
public:
    mutable size_t sz = 0;
    mutable bool sizecomputed = false;
    mutable std::vector<valms> totality {};
    itrpos getitrpos(const bool track = true) const;
    mutable bool computed = false;
    mutable LONGINT pos = -1;
    virtual size_t getsize() const
    {
        if (!sizecomputed)
        {
            sizecomputed = true;
            if (!computed)
                compute();
            sz = totality.size();
        };
        return sz;
    }
    measuretype t = mtdiscrete;
    // virtual void clear()
    // {
        // totality.clear();
        // computed = false;
        // sizecomputed = false;
        // sz = 0;
        // reset();
    // }
    virtual void reset() const
    {
        pos = -1;
    }
    virtual void compute() const
    {
        if (computed)
            return;
        if (!sizecomputed)
            sz = getsize();
        while (pos < sz)
            getnext();
        computed = true;
        reset();
    };
    virtual bool ended() const
    {
        return pos+1 >= getsize();
    }
    virtual valms getnext() const
    {
        if (computed)
            return totality[++pos];
        compute();
        return totality[++pos];
    }
    virtual bool iselt( valms v ) const {
        reset();
        while (!ended()) {
            valms u = getnext();
            if (mtareequal(v,u))
                return true;
        }
        return false;
    }
    virtual void invalidate ()
    {
        totality.clear();
        computed = false;
        sizecomputed = false;
        sz = 0;
        reset();
    }
    virtual void cleanup() {totality.clear(); pos = -1;};
    setitr() {}
    setitr( std::vector<valms> totalityin ) : totality(std::move(totalityin)) {}

    virtual ~setitr() = default;

    virtual std::unique_ptr<setitr> clone() const
    {   // may want to add getitrpos here and make sure totality is computed
        auto res = std::make_unique<setitr>(totality);
        res->t = t;
        res->computed = computed;
        return res;
    }
};

inline valms::valms() = default;
inline valms::~valms() = default;

inline valms::valms(const valms& other)
    : t(other.t), v(other.v),
      seti(other.seti ? other.seti->clone() : nullptr), // or nullptr if seti shouldn't be cloned
      uv(other.uv) {}

inline valms& valms::operator=(const valms& other)
{
    if (this != &other) {
        t = other.t;
        v = other.v;
        seti = other.seti ? other.seti->clone() : nullptr; // or nullptr
        uv = other.uv;
    }
    return *this;
}

inline valms::valms(valms&&) noexcept = default;
inline valms& valms::operator=(valms&&) noexcept = default;



class itrpos
{
protected:
    size_t sz_;
public:
    // std::shared_ptr<setitr> parent = nullptr;
    const setitr* parent;
    explicit itrpos(setitr* p) : parent(p),sz_(p->getsize()) {}

    mutable LONGINT pos = -1;

    bool ended() const
    {
        return (pos + 1 >= static_cast<size_t>(parent->getsize()));
    }

    void reset() const { pos = -1; }
    size_t getsize() const { return parent->getsize(); }

  /*
    virtual const valms& getnext()
    {
        ++pos;

        // 1. Safe fast path if already cached in parent->totality
        if (pos >= 0 && static_cast<size_t>(pos) < parent->totality.size()) {
            return parent->totality[pos];
        }

        // 2. Lazily advance parent only if not already marked computed and within size
        if (!parent->computed && pos >= 0 && static_cast<size_t>(pos) < getsize()) {
            while (parent->totality.size() <= static_cast<size_t>(pos) && !parent->ended()) {
                parent->getnext();
            }
            if (static_cast<size_t>(pos) < parent->totality.size()) {
                return parent->totality[pos];
            }
        }

        // 3. Past the end: return safe empty sentinel (t == mtbool, false)
        static const valms empty_val{};
        return empty_val;
    }
*/

    virtual const valms& getnext()
    {
        pos++;
        if (parent->computed && static_cast<size_t>(pos) < parent->totality.size())
            return parent->totality[pos];
        if (pos < parent->totality.size())
        {
            return parent->totality[pos]; // No copy, returns reference into totality
        } else
        {
            if (pos < sz_)
                while (parent->totality.size() <= pos)
                {
                    parent->getnext();
                }
            if (pos < parent->totality.size())
                return parent->totality[pos];
        }
        static const valms empty_val{}; // Fallback if out-of-bounds
        return empty_val;
    }

    /*
    virtual valms getnext()
    {


        if (ended())
            std::cout << "itrpos.getnext() called with ended == true\n";
        ++pos;
        while (pos >= parent->totality.size() && !parent->ended())
        {
            // if (parent->pos+1 > parent->totality.size())
            // {
                // std::cout << "parent pos of " << parent->pos << " exceeds parent totality size of " << parent->totality.size() << "\n";
                // parent->reset();
            // }
            while (parent->pos+1 < parent->totality.size())
            {
                std::cout << "pos " << pos << ", parent->pos == " << parent->pos << ", parent->totality.size() == " << parent->totality.size() << std::endl;
                if (parent->ended())
                    break;
                std::cout << "itrpos::getnext calling parent->getnext...\n";
                parent->getnext();
                std::cout << "...complete\n";

            }
            if (!parent->ended())
            {
                // std::cout << "[2] itrpos::getnext calling parent->getnext...\n";
                parent->getnext();
                // std::cout << "[2] ...complete\n";
            }
        }
        if (pos < parent->totality.size())
        {
            //std::cout << "pos == " << pos << std::endl;
            // std::cout << "parent totality pos t == " << parent->totality[pos].t << std::endl;
            // std::cout << "iv " << parent->totality[pos].v.iv << std::endl;

            return parent->totality[pos];
        } else {
            std::cerr << "pos == " << pos << " exceeds parent totality size of " << parent->totality.size() << ", ended() == " << this->ended() << "\n";
            exit(1);
        }
    }*/


    explicit itrpos(const setitr* p) : parent(p) {}
    explicit itrpos(const std::shared_ptr<setitr>& parentin) : parent(parentin.get()) {}
    explicit itrpos(const std::unique_ptr<setitr>& parentin) : parent(parentin.get()) {}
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






#endif //FLAGCALC_SETITR_H