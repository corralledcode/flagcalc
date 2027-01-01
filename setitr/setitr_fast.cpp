//
// Created by peter on 2026-12-25.
//
#include "setitr_fast.h"
#include "setitr_derived0.h"
#include "setitr_derived1.h"

#include <cstring>


// XOR (Symmetric Difference): out = a ^ b
void fast_set_symmetric_difference(
    const abstractsetitrint& a,
    const abstractsetitrint& b,
    uint64_t* __restrict out)
{
    const size_t n1 = a.num_words;
    const size_t n2 = b.num_words;
    const uint64_t* __restrict p1 = a.data();
    const uint64_t* __restrict p2 = b.data();

    if (n1 <= n2) {
        size_t w = 0;
        for (; w < n1; ++w) out[w] = p1[w] ^ p2[w];
        if (w < n2) std::memcpy(out + w, p2 + w, (n2 - w) * sizeof(uint64_t));
    } else {
        size_t w = 0;
        for (; w < n2; ++w) out[w] = p1[w] ^ p2[w];
        if (w < n1) std::memcpy(out + w, p1 + w, (n1 - w) * sizeof(uint64_t));
    }
}

// AND (Intersection): out = a & b (result can only have bits up to min(n1, n2))
void fast_set_intersection(
    const abstractsetitrint& a,
    const abstractsetitrint& b,
    uint64_t* __restrict out,
    size_t out_words)
{
    const size_t min_n = std::min(a.num_words, b.num_words);
    const uint64_t* __restrict p1 = a.data();
    const uint64_t* __restrict p2 = b.data();

    for (size_t w = 0; w < min_n; ++w) out[w] = p1[w] & p2[w];
    if (min_n < out_words) {
        std::memset(out + min_n, 0, (out_words - min_n) * sizeof(uint64_t));
    }
}

// OR (Union): out = a | b
void fast_set_union(
    const abstractsetitrint& a,
    const abstractsetitrint& b,
    uint64_t* __restrict out)
{
    const size_t n1 = a.num_words;
    const size_t n2 = b.num_words;
    const uint64_t* __restrict p1 = a.data();
    const uint64_t* __restrict p2 = b.data();

    if (n1 <= n2) {
        size_t w = 0;
        for (; w < n1; ++w) out[w] = p1[w] | p2[w];
        if (w < n2) std::memcpy(out + w, p2 + w, (n2 - w) * sizeof(uint64_t));
    } else {
        size_t w = 0;
        for (; w < n2; ++w) out[w] = p1[w] | p2[w];
        if (w < n1) std::memcpy(out + w, p1 + w, (n1 - w) * sizeof(uint64_t));
    }
}

// Set Minus (Difference): out = a \ b  (i.e. a & ~b)
void fast_set_minus(
    const abstractsetitrint& a,
    const abstractsetitrint& b,
    uint64_t* __restrict out)
{
    const size_t n1 = a.num_words;
    const size_t n2 = b.num_words;
    const uint64_t* __restrict p1 = a.data();
    const uint64_t* __restrict p2 = b.data();

    const size_t min_n = std::min(n1, n2);
    size_t w = 0;
    for (; w < min_n; ++w) out[w] = p1[w] & ~p2[w];
    if (w < n1) {
        std::memcpy(out + w, p1 + w, (n1 - w) * sizeof(uint64_t));
    }
}

SETITR_ptr_t<abstractsetitrint> fast_set_symmetric_difference(const abstractsetitrint& a, const abstractsetitrint& b) {
    const int sz_out = std::max(a.sz_parentset, b.sz_parentset);
    auto out = make_setitr<abstractsetitrint>(sz_out);
    if (out->num_words > 0) {
        fast_set_symmetric_difference(a, b, out->data());
    }
    return out;
}

SETITR_ptr_t<abstractsetitrint> fast_set_union(const abstractsetitrint& a, const abstractsetitrint& b) {
    const int sz_out = std::max(a.sz_parentset, b.sz_parentset);
    auto out = make_setitr<abstractsetitrint>(sz_out);
    if (out->num_words > 0) {
        fast_set_union(a, b, out->data());
    }
    return out;
}

SETITR_ptr_t<abstractsetitrint> fast_set_intersection(const abstractsetitrint& a, const abstractsetitrint& b) {
    const int sz_out = std::min(a.sz_parentset, b.sz_parentset);
    auto out = make_setitr<abstractsetitrint>(sz_out);
    if (out->num_words > 0) {
        fast_set_intersection(a, b, out->data(), out->num_words);
    }
    return out;
}

SETITR_ptr_t<abstractsetitrint> fast_set_minus(const abstractsetitrint& a, const abstractsetitrint& b) {
    const int sz_out = a.sz_parentset;
    auto out = make_setitr<abstractsetitrint>(sz_out);
    if (out->num_words > 0) {
        fast_set_minus(a, b, out->data());
    }
    return out;
}

/////////////////////////////////////////////////////////////////////////////////////////////////////////////

// 1. Subset: Is every element of A also in B? (A ⊆ B)
bool fast_is_subset(const abstractsetitrint& a, const abstractsetitrint& b) noexcept {
    const size_t n1 = a.num_words;
    const size_t n2 = b.num_words;
    const uint64_t* __restrict p1 = a.data();
    const uint64_t* __restrict p2 = b.data();

    const size_t min_n = std::min(n1, n2);
    for (size_t w = 0; w < min_n; ++w) {
        if ((p1[w] & ~p2[w]) != 0) return false; // Found an element in A not in B
    }
    // If A has more words than B, all remaining words in A must be empty
    for (size_t w = min_n; w < n1; ++w) {
        if (p1[w] != 0) return false;
    }
    return true;
}

// 2. Sets Equal: Do A and B contain the exact same elements? (A == B)
bool fast_sets_equal(const abstractsetitrint& a, const abstractsetitrint& b) noexcept {
    const size_t n1 = a.num_words;
    const size_t n2 = b.num_words;
    const uint64_t* __restrict p1 = a.data();
    const uint64_t* __restrict p2 = b.data();

    const size_t min_n = std::min(n1, n2);
    for (size_t w = 0; w < min_n; ++w) {
        if (p1[w] != p2[w]) return false;
    }
    // Any trailing words in the longer set must be all zeros
    for (size_t w = min_n; w < n1; ++w) {
        if (p1[w] != 0) return false;
    }
    for (size_t w = min_n; w < n2; ++w) {
        if (p2[w] != 0) return false;
    }
    return true;
}

// 3. Proper Subset: Is A strictly contained in B? (A ⊂ B)
// Single-pass: checks A ⊆ B and A != B simultaneously
bool fast_is_proper_subset(const abstractsetitrint& a, const abstractsetitrint& b) noexcept {
    const size_t n1 = a.num_words;
    const size_t n2 = b.num_words;
    const uint64_t* __restrict p1 = a.data();
    const uint64_t* __restrict p2 = b.data();

    const size_t min_n = std::min(n1, n2);
    bool strictly_smaller = false;

    for (size_t w = 0; w < min_n; ++w) {
        if ((p1[w] & ~p2[w]) != 0) return false; // Not a subset
        if (p1[w] != p2[w]) strictly_smaller = true;
    }
    for (size_t w = min_n; w < n1; ++w) {
        if (p1[w] != 0) return false; // A has elements beyond B's range
    }
    for (size_t w = min_n; w < n2; ++w) {
        if (p2[w] != 0) strictly_smaller = true; // B has extra elements
    }
    return strictly_smaller;
}

// 4. Sets Disjoint: Do A and B have no elements in common? (A ∩ B = ∅)
bool fast_sets_disjoint(const abstractsetitrint& a, const abstractsetitrint& b) noexcept {
    const size_t min_n = std::min(a.num_words, b.num_words);
    const uint64_t* __restrict p1 = a.data();
    const uint64_t* __restrict p2 = b.data();

    for (size_t w = 0; w < min_n; ++w) {
        if ((p1[w] & p2[w]) != 0) return false;
    }
    return true;
}

// 5. Sets Meet (Intersect): Do A and B share at least one element? (A ∩ B ≠ ∅)
bool fast_sets_meet(const abstractsetitrint& a, const abstractsetitrint& b) noexcept {
    return !fast_sets_disjoint(a, b);
}

////////////////////

bool fastboolsetops( const abstractsetitrint& setA, const abstractsetitrint& setB, const formulaoperator fo ) {
    switch (fo) {
    case formulaoperator::folte:
        return fast_is_subset( setA, setB );
    case formulaoperator::folt:
        return fast_is_proper_subset( setA, setB );
    case formulaoperator::fogte:
        return fast_is_subset( setB, setA);
    case formulaoperator::fogt:
        return fast_is_proper_subset(  setB, setA );
    case formulaoperator::foe:
        return fast_sets_equal( setA, setB );
    case formulaoperator::fone:
        return !fast_sets_equal( setA, setB );
    case formulaoperator::fomeet:
        return !fast_sets_disjoint( setA, setB );
    case formulaoperator::fodisjoint:
        return fast_sets_disjoint(setA, setB );
    }
    return false;
}









/* the tuple union is an appending */


template<typename T>
bool fasttupleinitialsegment( const setitrtuple<T>& eltsA, const setitrtuple<T>& eltsB) {
    bool res = eltsA.length <= eltsB.length;
    for (VERTEX_t i = 0; res && i < eltsA.length; i++) {
        res = res && eltsA[i] == eltsB[i];
    }
    return res;
}

template<typename T>
void fasttupleunion( const std::vector<const setitrtuple<T>*> tuples, T* out) {
    // it assumes out is already allocated
    size_t length = 0;
    for (auto t : tuples)
    {
        memcpy(out + length, t->elts, t->length * sizeof(T));
    }
}
template<typename T>
void fasttuplesetminus( const setitrtuple<T>* eltsA, const setitrtuple<T>* eltsB, T* out) {
    // it looks at indices where the two have the same element, and subtracts them
    // it assumes out is already allocated
    auto deprecated = static_cast<bool*>(malloc(eltsA->length * sizeof(bool)));
    memset(deprecated, false, eltsA->length * sizeof(T));
    for (VERTEX_t i = 0; i < eltsA->length; ++i)
        for (VERTEX_t j = 0; !deprecated[i] && j < eltsB->length; ++j) {
            deprecated[i] = deprecated[i] || ((*eltsA)[i] == (*eltsB)[j]);
        }
    int pos = 0;
    auto length = eltsA->length;;
    for (VERTEX_t i = 0; i < eltsA->length; ++i)
        if (!deprecated[i]) {
            out[pos++] = (*eltsA)[i];
            length = pos;
        }
    free(deprecated);
}

template<typename T>
void fasttupleintersection(const std::vector<const setitrtuple<T>*> tuples, T* out) {
    // the convention here is that the "tuple" on the right be treated as a set, so this is like subtracting its complement
    // bool deprecated[lengthA]; won't compile in MSV
    if (tuples.empty())
        std::cerr << "Cannot call fasttupleintersection with empty tuple list\n";
    auto deprecated = static_cast<BOOL_t*>(malloc(tuples[0]->length * sizeof(BOOL_t)));
    // memset(deprecated, true, eltsA->length * sizeof(bool));
    for (size_t i = 0; i < tuples[0]->length; ++i)
        deprecated[i] = true;
    for (size_t i = 0; i < tuples[0]->length; ++i)
        for (auto j = 1; j < tuples.size(); ++j)
            for (size_t k = 0; deprecated[i] && k < tuples[j]->length; ++k) {
                deprecated[i] = deprecated[i] && ((*tuples[j])[i] != (*tuples[j])[k]);
            }
    int pos = 0;
    size_t length = 0;
    for (size_t i = 0; i < tuples[0]->length; ++i)
        if (!deprecated[i]) {
            out[pos++] = (*tuples[0])[i];
            length = pos;
        }
    free(deprecated);
}
template<typename T>
bool fasttuplemeet( const size_t n, const setitrtuple<T>* eltsA, const setitrtuple<T>* eltsB) {
    const int length = eltsA->length < eltsB->length ? eltsA->length : eltsB->length;
    size_t j = 0;
    for (auto i = 0; i < length; i++) {
        if ((*eltsA)[i] == (*eltsB)[i]) {
            ++j;
            if (j >= n)
                return true;
        }
    }
    return false;
}
template<typename T>
bool fasttupledisjoint( const size_t n, const setitrtuple<T>* eltsA, const setitrtuple<T>* eltsB) {
    return !fasttuplemeet( n, eltsA, eltsB );
}
template<typename T>
bool fasttupleequal( const setitrtuple<T>* eltsA, const setitrtuple<T>* eltsB) {
    if (eltsA->length != eltsB->length)
        return false;
    for (auto i = 0; i < eltsA->length; ++i) {
        if ((*eltsA)[i] != (*eltsB)[i])
            return false;
    }
    return true;
}

bool slowtupleinitialsegment( const itrpos& tupleA, const itrpos& tupleB ) {
    auto itrA = tupleA;
    auto itrB = tupleB;
    while (!itrA.ended()) {
        if (itrB.ended())
            return false;
        const valms& v = itrA.getnext();
        const valms& w = itrB.getnext();
        if (!mtareequal( v, w ))
            return false;
    }
    return true;
}
bool slowtuplemeet( itrpos& tupleA, itrpos& tupleB, const int n ) {
    int cnt = 0;
    tupleA.reset();
    tupleB.reset();
    while (!tupleA.ended()) {
        const valms& a = tupleA.getnext();
        while (!tupleB.ended()) {
            const valms& b = tupleB.getnext();
            if (mtareequal( a, b )) {
                cnt++;
                if (cnt >= n)
                    return true;
            }
        }
    }
    return false;
}
bool slowtupledisjoint( itrpos& tupleA, itrpos& tupleB, const int n ) {
    return !slowtuplemeet( tupleA, tupleB, n );
}

template<typename T>
static bool fastbooltupleops( const setitrtuple<T>* tupleA, const setitrtuple<T>* tupleB, const formulaoperator fo ) {
    switch (fo) {
    case formulaoperator::folte:
        return fasttupleinitialsegment( *tupleA, *tupleB );
    case formulaoperator::folt:
        return fasttupleinitialsegment( *tupleA, *tupleB );
    case formulaoperator::fogte:
        return fasttupleinitialsegment( *tupleB, *tupleA );
    case formulaoperator::fogt:
        return fasttupleinitialsegment( *tupleB, *tupleA );
    case formulaoperator::foe:
        return fasttupleequal( tupleA, tupleB );
    case formulaoperator::fone:
        return !fasttupleequal( tupleA, tupleB );
    case formulaoperator::fomeet:
        return fasttuplemeet( 1, tupleA, tupleB );
    case formulaoperator::fodisjoint:
        return fasttupledisjoint( 1, tupleA, tupleB );
    default:
        std::cout << "Non-tuple operation applied to tuple\n";
    }
    return false;
}
template<typename T>
static setitrtuple<T>* fasttupleops( const std::vector<const setitrtuple<T>*> tuples, const formulaoperator fo ) {
    size_t length;
    switch (fo) {
    case formulaoperator::fodupeunion:
    case formulaoperator::foqdupeunion:
    case formulaoperator::foqunion:
    case formulaoperator::founion:
        length = 0;
        for (auto t : tuples)
            length += t->getsize();
        break;
    case formulaoperator::fosetminus:
    case formulaoperator::fointersection:
    case formulaoperator::foqintersection:
        length = tuples[0]->getsize();
        break;
    default:
        std::cerr << "Cannot call fasttupleops with non-tuple operator\n";
    }
    auto elts = static_cast<T*>(malloc(length & sizeof(T)));
    switch (fo) {
    case formulaoperator::fodupeunion:
    case formulaoperator::foqdupeunion:
    case formulaoperator::foqunion:
    case formulaoperator::founion:
        fasttupleunion<T>( tuples, elts );
        break;
    case formulaoperator::fosetminus:
        if (tuples.size() == 2)
            fasttuplesetminus<T>( tuples[0], tuples[1], elts );
        else
            std::cerr << "Cannot call fasttuplesetminus with other than two tuples\n";
        break;
    case formulaoperator::fointersection:
    case formulaoperator::foqintersection:
        fasttupleintersection<T>( tuples, elts );
        break;
    default:
        std::cerr << "Cannot call fasttupleops with non-tuple operator\n";
    }
    auto out = make_setitr<setitrtuple<T>>(length, elts);
    return out;
}


/*
template<typename T>
class setitrtuplefastpluralops : public abstractops {
public:
    std::vector<const setitrtuple<T>*> casts;
    // std::shared_ptr<setitr> superset;

    SETITR_ptr setops( const formulaoperator fo )  override {
        LONGINT length;
        switch (fo) {
        case formulaoperator::foqdupeunion:
        case formulaoperator::foqunion: {
            length = 0;
            for (auto c : casts)
                length += c->length;
            break; }
        case formulaoperator::foqintersection: {
            if (!casts.empty())
                length = casts[0]->length;
            else
                length = 0;
            break; }
        default: std::cerr << "No support for fast plural tuple ops other than union and intersection\n";
            length = 0;
            exit(1);
        }
        auto out = new setitrtuple<T>( length );
        switch (fo) {
        case formulaoperator::foqdupeunion:
        case formulaoperator::foqunion: {
            memset(out->elts,false,sizeof(T)*length);
            int pos = 0;
            for (auto j = 0; j < casts.size(); ++j)
                for (auto i = 0; i < casts[j]->length; ++i)
                    out->elts[pos++] = casts[j]->elts[i];
            break;
        }
        case formulaoperator::foqintersection: {
            // memset(out->elts,true,sizeof(bool)*(maxint + 1));
            std::cerr << "No support for BIGCAP of tuples. Try using TupletoSet. Proceeding with zero tuple.\n";
            memset(out->elts,0,sizeof(T)*length);
            break;
        }

        }
        if (casts.empty()) {
            // std::cout << "Less than one set passed to plural ops\n";
        }
        std::unique_ptr<setitrtuple<T>> res;
        // res = new setitrsubset(superset->getitrpos(true),out);
        res.reset(out);
        return res;
    }
    bool boolsetops(const formulaoperator fo) override {std::cerr << "Uncoded branch, plural boolean set ops\n"; return 0;}
    setitrtuplefastpluralops( std::vector<const setitrtuple<T>*> castsin )
    : abstractops({}), casts{castsin} {}
};

*/


///////////////////////////////////////////////////////////////////////////////////

// ABOVE tuple material, BELOW set material

//////////////////////////////////////////////////////////////////////////////////


class slowsetops : public abstractops
{
public:
    size_t setopcount(const formulaoperator fo, const size_t cutoff = INT_MAX)
    {
        return 0;
    }

    // Returns true iff the common intersection (S_0 & S_1 & ... & S_{k-1}) is non-empty.
    // - k == 0: false (empty family has no elements)
    // - k == 1: true iff S_0 is non-empty
    bool all_meet()
    {
        return false;
    }

    // Returns true iff every pair of sets is disjoint (S_i & S_j == 0 for all i != j).
    // - k <= 1: vacuously true
    bool pairwise_disjoint()
    {
        return true;
    }

    SETITR_ptr setops(const formulaoperator fo) override {
        if (casts.empty()) {
            return make_setitr<setitr>();
        }
        SETITR_ptr out = nullptr;
        switch (fo)
        {
        case formulaoperator::foqdupeunion:
        case formulaoperator::fodupeunion: {
            out = make_setitr<setitrunion<true>>(casts);
            break;
        }
        case formulaoperator::founion:
        case formulaoperator::foqunion: {
            out = make_setitr<setitrunion<false>>(casts);
            break;
        }

        case formulaoperator::foqintersection:
        case formulaoperator::fointersection: {
            out = make_setitr<setitrintersection>(casts);
            break;
        }
        case formulaoperator::fosetxor: { // Plural XOR (elements in an odd number of sets);
            out = make_setitr<setitrsetxor>( casts );
            break;
            }
        case formulaoperator::fosetminus:
            {
                if (casts.size() == 2) out = make_setitr<setitrsetminus>( casts[0], casts[1]);
                break;
            }

        default: out = make_setitr<setitr>();
        }
        return std::move(out);
    }

    bool boolsetops( const formulaoperator fo ) override
    {
        bool b;
        if (casts.size() == 2)
        {
            auto tmpitrA = casts[0]->getitrpos(false);
            auto tmpitrB = casts[1]->getitrpos(false);
            switch (fo) {
            case formulaoperator::folte:
                b = setsubseteq( tmpitrA, tmpitrB );
                break;
            case formulaoperator::folt:
                b = setsubseteq( tmpitrA, tmpitrB ) && !setsubseteq( tmpitrB, tmpitrA );
                break;
            case formulaoperator::fogte:
                b = setsubseteq( tmpitrB, tmpitrA );
                break;
            case formulaoperator::fogt:
                b = setsubseteq( tmpitrB, tmpitrA ) && !setsubseteq( tmpitrA, tmpitrB );
                break;
            case formulaoperator::foe:
                b = setsubseteq( tmpitrB, tmpitrA ) && setsubseteq( tmpitrA, tmpitrB );
                break;
            case formulaoperator::fone:
                b = !setsubseteq( tmpitrB, tmpitrA ) || !setsubseteq( tmpitrA, tmpitrB );
                break;
            case formulaoperator::fomeet: {
                auto tmp = new setitrintersection( casts );
                b = tmp->getsize() > 0;
                delete tmp;
                break;}
            case formulaoperator::fodisjoint: {
                auto tmp = new setitrintersection( casts );
                b = tmp->getsize() == 0;
                delete tmp;
                break;}
            default:
                std::cout << "boolsetops (slow) called with non-set or non boolean operator\n";
                b = false;
                break;
            }

        } else {

            switch (fo)
            {
            case formulaoperator::fomeet:
                b = all_meet();
                break;
            case formulaoperator::fodisjoint:
            case formulaoperator::fonot:
                b = pairwise_disjoint();
                break;
            default: b= false;
            }
        }
        return b;

    }

    slowsetops( const std::vector<const setitr*>& castsin ) : abstractops(castsin) {}
    // constructor goes here for slowsetops...
};

//////////////////////////////////////////////////////////////////////////////////


class fastsetops : public abstractops {
public:
    const std::vector<const abstractsetitrint* > casts_aint;

    size_t setopcount(const formulaoperator fo, const size_t cutoff = INT_MAX)
    {
        size_t sz;
        if (casts_aint.empty()) return 0;

        switch (fo) {
        case formulaoperator::foqdupeunion:
        case formulaoperator::founion:
        case formulaoperator::foqunion:
        case formulaoperator::fodupeunion:
        case formulaoperator::fodisjoint:
        case formulaoperator::fosetxor:
            sz = 0;
            for (const abstractsetitrint* c : casts_aint) {
                if (c->sz_parentset > sz) sz = c->sz_parentset;
                if (sz >= cutoff) break;
            }
            break;
        case formulaoperator::fointersection:
        case formulaoperator::foqintersection:
        case formulaoperator::fomeet:
            sz = (casts_aint)[0]->sz_parentset;
            for (const abstractsetitrint* c : casts_aint) {
                if (c->sz_parentset < sz) sz = c->sz_parentset;
                if (sz <= cutoff && cutoff != INT_MAX) break;
            }
            break;
        case formulaoperator::fosetminus:
            sz = (casts_aint)[0]->sz_parentset;
            break;
            /*
        case formulaoperator::fosymmdiff:
                */
        default:
            return 0;
        }
        return sz;
    }

    // Returns true iff the common intersection (S_0 & S_1 & ... & S_{k-1}) is non-empty.
    // - k == 0: false (empty family has no elements)
    // - k == 1: true iff S_0 is non-empty
    bool all_meet()
    {
        size_t num_words = words_for_size(setopcount(formulaoperator::fomeet));
        const size_t k = casts_aint.size();
        if (k == 0 || num_words == 0) return false;

        if (k == 1) {
            const uint64_t* p = casts_aint[0]->data();
            for (size_t w = 0; w < num_words; ++w) {
                if (p[w] != 0) return true;
            }
            return false;
        }

        std::vector<const uint64_t*> ptrs;
        ptrs.reserve(k);
        for (const auto& s : casts_aint) ptrs.push_back(s->data());

        for (size_t w = 0; w < num_words; ++w) {
            uint64_t common = ptrs[0][w];
            for (size_t i = 1; i < k && common != 0; ++i) {
                common &= ptrs[i][w];
            }
            if (common != 0) return true; // found at least one element in all k sets
        }
        return false;
    }

    // Returns true iff every pair of sets is disjoint (S_i & S_j == 0 for all i != j).
    // - k <= 1: vacuously true
    bool pairwise_disjoint()
    {
        size_t num_words = words_for_size(setopcount(formulaoperator::fomeet));
        const size_t k = casts_aint.size();
        if (k <= 1 || num_words == 0) return true;

        std::vector<const uint64_t*> ptrs;
        ptrs.reserve(k);
        for (const auto& s : casts_aint) ptrs.push_back(s->data());

        for (size_t w = 0; w < num_words; ++w) {
            uint64_t seen = 0;
            for (size_t i = 0; i < k; ++i) {
                const uint64_t word = ptrs[i][w];
                if ((seen & word) != 0) return false; // bit appeared in at least two sets
                seen |= word;
            }
        }
        return true;
    }



    SETITR_ptr setops(const formulaoperator fo) override {
        if (casts_aint.empty()) {
            return make_setitr<setitr>();
        }
        auto sz = setopcount(fo);
        SETITR_ptr_t<abstractsetitrint> out = nullptr;
        switch (fo) {
        case formulaoperator::foqdupeunion:
        case formulaoperator::founion:
        case formulaoperator::foqunion:
        case formulaoperator::fodupeunion:{
            // Accumulate OR word-by-word (or copy first set, then OR the rest)
            out = make_setitr<setitrint>(sz);
            uint64_t* __restrict dst = out->data();
            const size_t out_words = out->num_words;
            if (out_words == 0) return out;
            for (const abstractsetitrint* c : casts_aint) {
                const uint64_t* __restrict src = c->data();
                const size_t n = c->num_words;
                for (size_t w = 0; w < n; ++w) {
                    dst[w] |= src[w];
                }
            }
            break;
        }

        case formulaoperator::foqintersection:
        case formulaoperator::fointersection: {
            // Plural AND
            out = make_setitr<abstractsetitrint>(sz,true);
            uint64_t* __restrict dst = out->data();
            const size_t out_words = out->num_words;
            if (out_words == 0) return out;

            for (size_t i = 0; i < casts_aint.size(); ++i) {
                const uint64_t* __restrict src = casts_aint[i]->data();
                for (size_t w = 0; w < out_words; ++w) {
                    dst[w] &= src[w];
                }
            }
            break;
        }
            case formulaoperator::fosetxor: { // Plural XOR (elements in an odd number of sets);

                out = make_setitr<abstractsetitrint>(sz);
                uint64_t* __restrict dst = out->data();

                for (const abstractsetitrint* c : casts_aint) {
                    const uint64_t* __restrict src = c->data();
                    const size_t n = c->num_words;
                    for (size_t w = 0; w < n; ++w) {
                        dst[w] ^= src[w];
                    }
                }
                break;
            }
        case formulaoperator::fosetminus:
            {
                out = make_setitr<abstractsetitrint>(sz);
                uint64_t* __restrict dst = out->data();

                if (casts_aint.empty()) break;

                std::copy_n(casts_aint[0]->data(), casts_aint[0]->num_words, dst);

                for (auto i = 1; i < casts_aint.size(); ++i)
                    for (const abstractsetitrint* c : casts_aint) {
                        const uint64_t* __restrict src = c->data();
                        const size_t n = c->num_words;
                        for (size_t w = 0; w < n; ++w) {
                            dst[w] &= ~src[w];
                        }
                    }
                break;
            }

        default: out = make_setitr<abstractsetitrint>(0);
        }
        out->invalidate();
        return out;
    }
    bool boolsetops( const formulaoperator fo ) override {
        return fastboolsetops(*casts_aint[0],*casts_aint[1],fo);
        /*
        bool b;
        switch (fo)
        {
        case formulaoperator::foe:
            return _equal(*casts_aint[0],*casts_aint[1]);
        case formulaoperator::folt:
            return fast_is_proper_subset(*casts_aint[0],*casts_aint[1]);
        case formulaoperator::folte:
            return fast_is_subset(*casts_aint[0],*casts_aint[1]);
        case formulaoperator::fogt:
            return fast_is_proper_subset(*casts_aint[1],*casts_aint[0]);
        case formulaoperator::fogte:
            return fast_is_subset(*casts_aint[1],*casts_aint[0]);
        case formulaoperator::fomeet:
            b = all_meet();
            break;
        case formulaoperator::fodisjoint:
            b = pairwise_disjoint();
            break;
        case formulaoperator::fonot:
            b = casts_aint[0]->getsize() == 0;
            break;
        default: b= false;
        }
        return b; */
    }
    fastsetops( std::vector<const abstractsetitrint*> castsin )
    : abstractops(std::vector<const setitr*> (castsin.begin(),castsin.end())), casts_aint(castsin) {}
};


////////////////////////////////////// NOW A COUPLE DESCENDANTS OF setitrint WRAPPED UP:


class fastsetops_subset : public fastsetops
{
public:
    const std::vector<const setitrsubset*> casts_subset;
    SETITR_ptr setops (const formulaoperator fo) override
    {
        auto out = fastsetops::setops(fo);
        auto downcast = static_cast<abstractsetitrint*>(raw_ptr(out));
        auto subset = make_setitr<setitrsubset>(casts_subset[0]->superset, downcast->data());
        return subset;
    }
    bool boolsetops(const formulaoperator fo ) override
    {
        return fastsetops::boolsetops(fo);
    }
    fastsetops_subset( const std::vector<const setitrsubset*> castsin )
        : fastsetops(std::vector<SETITR_ptr_t<const abstractsetitrint>> (castsin.begin(),castsin.end())),
           casts_subset(castsin) {}
};
class fastsetops_2dwrapper : public fastsetops
{
public:
    const std::vector<const setitr2dwrapper*> casts_2d;
    SETITR_ptr setops (const formulaoperator fo) override
    {
        auto out = fastsetops::setops(fo);
        auto downcast = static_cast<abstractsetitrint*>(raw_ptr(out));
        auto subset = make_setitr<setitr2dwrapper>(downcast->data(), casts_2d[0]->dim);
        return subset;
    }
    bool boolsetops(const formulaoperator fo ) override
    {
        return fastsetops::boolsetops(fo);
    }
    fastsetops_2dwrapper( const std::vector<const setitr2dwrapper*> castsin )
        : fastsetops(std::vector<SETITR_ptr_t<const abstractsetitrint>> (castsin.begin(),castsin.end())),
           casts_2d(castsin) {}
};
class fastsetops_int : public fastsetops
{
public:
    const std::vector<const setitrint*> casts_int;
    SETITR_ptr setops (const formulaoperator fo) override
    {
        auto out = fastsetops::setops(fo);
        auto downcast = static_cast<abstractsetitrint*>(raw_ptr(out));
        auto itrint = make_setitr<setitrint>(downcast->data(), downcast->getsize());
        return itrint;
    }
    bool boolsetops(const formulaoperator fo ) override
    {
        return fastsetops::boolsetops(fo);
    }
    fastsetops_int( const std::vector<const setitrint*> castsin )
        : fastsetops(std::vector<SETITR_ptr_t<const abstractsetitrint>> (castsin.begin(),castsin.end())),
           casts_int(castsin) {}
};


////////////////////////////////////////////////////////////////// back to tuple material again

/*
class setitrtupleslowpluralops : public abstractops {
public:
    std::vector<const setitr*> tuples;
    SETITR_ptr setops( const formulaoperator fo ) override {
        if (tuples.empty())
            return make_setitr<setitr>();
        SETITR_ptr res = tuples.back()->clone();
        switch (fo) {
            case formulaoperator::foqunion:
            case formulaoperator::foqdupeunion:
                {
                    int i = tuples.size() - 1;
                    if (i > 0)
                    {
                        i--;
                        while (i >= 0)
                        {
                            auto setB = tuples[i--];
                            res = make_setitr<setitrtupleappend>(raw_ptr(res), setB);
                        }
                    }
                    return res;
                    break;
                }
            case formulaoperator::foqintersection:
                {
                    std::cerr << "No support for plural tuple intersection (BIGCAP)\n";
                    return res;
                    break;
                }
            default:
                std::cerr << "setpluralops (slow) called with unsupported operator\n";
                exit(1);
                break;
        }
        return res;
    }

    size_t setopunioncount( const size_t cutoff, const formulaoperator fo )  {
        int length = 0;
        for (auto c : tuples)
            length += c->getsize();
        return length;
    }
    size_t setopintersectioncount( const size_t cutoff, const formulaoperator fo ) {
        if (tuples.size() > 0)
            return tuples[0]->getsize();
        return 0;
    }

    bool boolsetops( const formulaoperator fo ) override {
        if (tuples.size() < 2) {
            std::cerr << "Less than two sets passed to tuple plural bool ops\n";
            return false;
        }
        if (fo != formulaoperator::fomeet && fo != formulaoperator::fodisjoint) {
            std::cerr << "No support for plural tuple bool ops other than for 'meet' and 'disjoint'; try pairwise (ii)\n";
            return false;
        }
        if (fo == formulaoperator::fomeet)
            return setopintersectioncount( 1, formulaoperator::fointersection ) > 0 ? true : false;
        else
            return setopintersectioncount(1, formulaoperator::fointersection ) < 1 ? true : false;
    }


    setitrtupleslowpluralops( std::vector<const setitr*> tuplesin ) : abstractops({}), tuples{std::move(tuplesin)} {}
};
*/

template<typename T>
class setitrtuplefastops : public abstractops
{
public:
    const std::vector<const setitrtuple<T>*> tuples {};

    SETITR_ptr setops( const formulaoperator fo )  override {
        auto out = fasttupleops<T>( tuples, fo );
        return SETITR_ptr(out);
    }
    bool boolsetops( const formulaoperator fo ) override {
        if (tuples.size() != 2)
        {
            std::cerr << "Error: setitrtuplefastops::boolsetops called with wrong number of tuples" << std::endl;
            return false;
        }
        return fastbooltupleops<T>( tuples[0], tuples[1], fo );
    }
    setitrtuplefastops( const std::vector<const setitrtuple<T>*> tuplesin ) : abstractops({}), tuples{tuplesin} {}
};

    class setitrtupleslowops : public abstractops {
    public:
        std::vector< const setitr* > tuples = {};
        SETITR_ptr setops( const formulaoperator fo )  override {
            switch (fo)
            {
            case formulaoperator::founion:
            case formulaoperator::fodupeunion:
                return make_setitr<setitrtupleappend>( tuples );
            case formulaoperator::fosetminus:
                if (tuples.size() != 2)
                {
                    std::cerr << "tupleops (slow) called with other than two tuples\n";
                    return nullptr;
                }
                return make_setitr<setitrsetminus>( tuples[0],tuples[1] );
            case formulaoperator::fointersection:
                return make_setitr<setitrintersection>( tuples );
            default:
                std::cerr << "tupleops (slow) called with non-set operator\n";
                return nullptr;
            }
        }
        bool boolsetops( const formulaoperator fo ) override
        {
            if (tuples.size() != 2) {
                std::cerr << "tupleops (slow) called with other than two tuples\n";
                return false;
            }
            auto tmpitrA = tuples[0]->getitrpos(false);
            auto tmpitrB = tuples[1]->getitrpos(false);
            bool out;
            switch (fo) {
            case formulaoperator::folte:
                out = slowtupleinitialsegment( tmpitrA, tmpitrB );
                break;
            case formulaoperator::folt:
                out = slowtupleinitialsegment( tmpitrA, tmpitrB ) && tmpitrA.getsize() < tmpitrB.getsize();
                break;
            case formulaoperator::fogte:
                out = slowtupleinitialsegment( tmpitrB, tmpitrA );
                break;
            case formulaoperator::fogt:
                out = slowtupleinitialsegment( tmpitrB, tmpitrA ) && tmpitrB.getsize() < tmpitrA.getsize();
                break;
            case formulaoperator::foe:
                out = slowtupleinitialsegment( tmpitrA, tmpitrB ) && tmpitrB.getsize() == tmpitrA.getsize();
                break;
            case formulaoperator::fone:
                out = !slowtupleinitialsegment( tmpitrA, tmpitrB ) || tmpitrB.getsize() != tmpitrA.getsize();
                break;
            case formulaoperator::fodisjoint:
                out = !slowtuplemeet( tmpitrA, tmpitrB, 1 );
                break;
            case formulaoperator::fomeet:
                out = slowtuplemeet( tmpitrA, tmpitrB, 1 );
                break;

            default:
                std::cout << "tuple boolsetops (slow) called with non-set or non boolean operator\n";
                break;
            }
            return out;
        }
        setitrtupleslowops(  std::vector< const setitr* >& tuplesin ) : abstractops({}), tuples{tuplesin} {}
    };



    ///////////////////////////////////////////////////////////////////////////////////////////////////
///
/// MAKE-ing SUBSETS
///
//////////////////////////////////////////////////////////////////////////////////////////////////


    // fastmakeintsubset ?

    class fastmakesubset : public abstractmakesubset {
    protected:
        size_t parentsz_;
        const abstractsetitrint* parentitrint_;
    public:


        SETITR_ptr makesubset( bool* elts ) override
        {
            std::cerr << "not implemented fastmakesubset signature\n";
            return nullptr;
            // auto res = make_setitr<setitrint>( elts, parentsz_ );
            // std::fill_n(res->data(), res->num_words, 0ULL);
            // auto out = make_setitr<setitrsubset>(parentitrint_.getitrpos(),std::move(res));
            // return out;
        };
        SETITR_ptr makesubset( uint64_t* slice ) override {
            const auto num_words = parentitrint_->num_words;
            // auto res_ = new uint64_t[num_words];
            auto res_ = make_setitr<abstractsetitrint>(parentitrint_->sz_parentset);
            apply_mask_to_bitset_superset(parentitrint_->data(), parentitrint_->num_words, slice , res_->data());
            // for (int i = 0; i < parentitrint_->sz; ++i)
            // {
            // std::cout << res_->test(i) << " ";
            // }
            // std::cout << std::endl;
            res_->invalidate();
            return res_;

        }
        size_t lookupidx( const EDGE_t idxin ) override
        {
            return parentitrint_->test(idxin);
        }
        int getmaxint() override
        {
            return parentitrint_->sz_parentset-1; // dinosaur
        }

        // size_t lookupidx( const size_t idxin ) override {return parentitrint_->totality[idxin].v.iv;}
        fastmakesubset( const abstractsetitrint* supersetin ) : abstractmakesubset(supersetin), parentitrint_(supersetin), parentsz_(supersetin->getsize()) {}
    };
    class fastmake2dwrappersubset : public fastmakesubset {
    public:

        const VERTEX_t dim;
        SETITR_ptr makesubset( bool* elts ) override
        {
            std::cerr << "not implemented fastmakesubset signature\n";
            return nullptr;
            // auto res = make_setitr<setitrint>( elts, parentsz_ );
            // std::fill_n(res->data(), res->num_words, 0ULL);
            // auto out = make_setitr<setitrsubset>(parentitrint_->getitrpos(),std::move(res));
            // return out;
        };
        SETITR_ptr makesubset( uint64_t* slice ) override {
            // const size_t num_words = (parentsz_ == 0) ? 0 : ((parentsz_ - 1) / 64) + 1;
            const auto num_words = parentitrint_->num_words;
            // auto res_ = new uint64_t[num_words];
            auto res_ = make_setitr<setitr2dwrapper>(dim);
            apply_mask_to_bitset_superset(parentitrint_->data(), parentitrint_->num_words, slice , res_->data());
            // for (int i = 0; i < parentitrint_->sz; ++i)
            // {
            // std::cout << res_->test(i) << " ";
            // }
            // std::cout << std::endl;
            res_->invalidate();
            return res_;
        }
        fastmake2dwrappersubset( const setitr2dwrapper* supersetin ) :
            fastmakesubset(supersetin), dim(supersetin->dim) {}
    };

    class fastmakesubsetsubset : public fastmakesubset {
    public:

        const setitr* superset;
        SETITR_ptr makesubset( bool* elts ) override
        {
            std::cerr << "not implemented fastmakesubset signature\n";
            return nullptr;
            // auto res = make_setitr<setitrint>( elts, parentsz_ );
            // std::fill_n(res->data(), res->num_words, 0ULL);
            // auto out = make_setitr<setitrsubset>(parentitrint_->getitrpos(),std::move(res));
            // return out;
        };
        SETITR_ptr makesubset( uint64_t* slice ) override {
            // const size_t num_words = (parentsz_ == 0) ? 0 : ((parentsz_ - 1) / 64) + 1;
            const auto num_words = parentitrint_->num_words;
            // auto res_ = new uint64_t[num_words];
            auto res_ = make_setitr<setitrsubset>(superset);
            apply_mask_to_bitset_superset(parentitrint_->data(), parentitrint_->num_words, slice , res_->data());
            // for (int i = 0; i < parentitrint_->sz; ++i)
            // {
            // std::cout << res_->test(i) << " ";
            // }
            // std::cout << std::endl;
            res_->invalidate();
            return res_;
        }
        fastmakesubsetsubset( const setitrsubset* supersetin ) :
            fastmakesubset(supersetin), superset(supersetin) {}
    };

class fastmakeintsubset : public fastmakesubset {
public:

    SETITR_ptr makesubset( bool* elts ) override
    {
        std::cerr << "not implemented fastmakesubset signature\n";
        return nullptr;
        // auto res = make_setitr<setitrint>( elts, parentsz_ );
        // std::fill_n(res->data(), res->num_words, 0ULL);
        // auto out = make_setitr<setitrsubset>(parentitrint_->getitrpos(),std::move(res));
        // return out;
    };
    SETITR_ptr makesubset( uint64_t* slice ) override {
        const auto num_words = parentitrint_->num_words;
        // auto res_ = new uint64_t[num_words];
        auto res_ = make_setitr<setitrint>(parentitrint_->sz_parentset);
        apply_mask_to_bitset_superset(parentitrint_->data(), parentitrint_->num_words, slice , res_->data());
        // for (int i = 0; i < parentitrint_->sz; ++i)
        // {
        // std::cout << res_->test(i) << " ";
        // }
        // std::cout << std::endl;
        res_->invalidate();
        return res_;
    }
    fastmakeintsubset( const setitrint* supersetin ) :
        fastmakesubset(supersetin) {}
};



    class slowmakesubset : public abstractmakesubset {
    public:
        const setitr* superset;
        SETITR_ptr makesubset( uint64_t* slice ) override
        {
            // std::cout << "SLOOOOWWW: "<< superset.getsize() <<"\n";
            auto out = make_setitr<setitrsubset>(superset,slice);
            out->invalidate();
            return out;
        };
        SETITR_ptr makesubset( bool* elts ) override {
            std::cerr << "not implemented slowmakesubset signature\n";
            return nullptr;
            // auto out = make_setitr<setitrsubset>(superset,elts);
            // return out;
        }
        slowmakesubset( const setitr* supersetin ) : abstractmakesubset(supersetin), superset{supersetin} {}
    };

    template<typename T>
    class fastmakesubsegment : public abstractmakesubsegment {
    public:
        const setitrtuple<T>* supertuple;
        SETITR_ptr makesubsegment( const size_t start, const size_t stop ) override {
            if (stop <= start)
                return make_setitr<setitr>();
            size_t length = stop - start;
            auto newelts = static_cast<T*>(malloc(sizeof(T) * length));
            memcpy(newelts,&supertuple[start],sizeof(T)*length);
            auto out = make_setitr<setitrtuple<T>>( length, newelts);
            return out;
        }
        fastmakesubsegment( const setitrtuple<T>* supertuplein ) : supertuple{supertuplein} {}
    };

    class slowmakesubsegment : public abstractmakesubsegment {
    public:
        const setitr* supertuple;
        SETITR_ptr makesubsegment(const size_t start, const size_t stop ) {
            auto out = make_setitr<setitrsubsegment>( supertuple, start, stop );
            return out;
        }
        size_t getlength() override
        {
            return supertuple->getsize();
        }
        slowmakesubsegment( const setitr* supertuplein ) : supertuple{supertuplein} {}
    };
    class slowmakereverse : public abstractmakereverse {
    public:
        const setitr* supertuple;
        SETITR_ptr makereverse() {
            auto itrpos = supertuple->getitrpos();
            auto out = make_setitr<setitrreverse>( itrpos );
            return out;
        }
        EDGE_t getlength() override
        {
            return supertuple->getsize();
        }
        slowmakereverse( const setitr* supertuplein ) : supertuple{supertuplein} {}
    };


    abstractmakesubset* getsubsetmaker(  const setitr* superset ) {
        if (auto cast = dynamic_cast<const setitr2dwrapper*>(superset))
            return new fastmake2dwrappersubset( cast );
        if (auto cast = dynamic_cast<const setitrsubset*>(superset))
            return new fastmakesubsetsubset( cast );
        if (auto cast = dynamic_cast<const setitrint*>(superset))
            return new fastmakeintsubset( cast );

        return new slowmakesubset( superset );
    }

    abstractmakesubsegment* getsubsegmentmaker( const setitr* superset ) {
        if (auto cast = dynamic_cast<const setitrtuple<LONGINT>*>(superset))
            return new fastmakesubsegment<LONGINT>( cast );
        if (auto cast = dynamic_cast<const setitrtuple<bool>*>(superset))
            return new fastmakesubsegment<bool>( cast );
        if (auto cast = dynamic_cast<const setitrtuple<double>*>(superset))
            return new fastmakesubsegment<double>( cast );
        return new slowmakesubsegment( superset );
    }

    abstractmakereverse* getreversemaker( const setitr* superset ) {
        /*
if (setitrtuple<int>* cast = dynamic_cast<setitrtuple<int>*>(superset))
    return new fastmakesubsegment<int>( cast );
if (setitrtuple<bool>* cast = dynamic_cast<setitrtuple<bool>*>(superset))
    return new fastmakesubsegment<bool>( cast );
if (setitrtuple<double>* cast = dynamic_cast<setitrtuple<double>*>(superset))
    return new fastmakesubsegment<double>( cast );*/
        return new slowmakereverse( superset );
    }


        ////////////////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////
///
/// NOW THE HEART OF IT ALL, THE "GET---" FUNCTIONS PROMISED IN THE HEADER
///
///
//////////////////////////////////////////////////////////////////////////


std::unique_ptr<abstractops> getsetops( std::vector<const setitr*> sets ) {
    bool all = true;
    int i = 0;
    if (sets.empty())
        return nullptr;
    bool aretheytuples = false;
    {

        all = true;
        i = 0;
        VERTEX_t dim = EMPTY_VERTEX;
        std::vector<const setitr2dwrapper*> casts {};
        while (all && i < sets.size()) {
            if (auto cast = dynamic_cast<const setitr2dwrapper*>(sets[i]))
            {
                casts.push_back(cast);
                all = all && (dim == EMPTY_VERTEX || cast->dim == dim);
                dim = cast->dim;
            } else
                all = false;
            ++i;
        }
        if (all) {
            if (!casts.empty())
                return std::make_unique<fastsetops_2dwrapper>( casts );
        }
    }
    {
        std::vector<const setitrsubset*> casts {};
        const setitr* parent = nullptr;
        if (auto cast = dynamic_cast<const setitrsubset*>(sets[0]))
        {
            casts.push_back(cast);
            parent = cast->superset;
        }
        all = true;
        i = 1;
        while (all && i < sets.size()) {
            if (auto cast = dynamic_cast<const setitrsubset*>(sets[i]))
                if (cast->superset == parent)
                    casts.push_back(cast);
                else
                    all = false;
            else
                all = false;
            ++i;
        }
        if (all) {
            if (!casts.empty())
                return std::make_unique<fastsetops_subset>( casts ); // note the assumption all have same superset..
        }
    }
    {
        all = true;
        i = 0;
        std::vector<const setitrint*> casts {};
        while (all && i < sets.size()) {
            if (auto cast = dynamic_cast<const setitrint*>(sets[i]))
                casts.push_back(cast);
            else
                all = false;
            ++i;
        }
        if (all) {
            if (!casts.empty())
                return std::make_unique<fastsetops_int>( casts );
        }
    }
    return std::make_unique<slowsetops>( sets );
}

template<typename T>
std::unique_ptr<abstractops> gettupleopshelper(  std::vector< const setitr* > tuples)
{
    std::vector<const setitrtuple<T>*> casts = {};
    if (tuples.empty())
        return nullptr;
    if (auto cast = dynamic_cast<const setitrtuple<T>*>(tuples[0]))
        for (int i = 0; i < tuples.size(); ++i)
            if (auto cast = dynamic_cast<const setitrtuple<T>*>(tuples[i]))
                casts.push_back(cast);
            else
                return nullptr;
    else
        return nullptr;
    return std::make_unique<setitrtuplefastops<T>>( casts );
}


std::unique_ptr<abstractops> gettupleops(  std::vector< const setitr* > sets )
{
    if (auto r = gettupleopshelper<LONGINT>(sets ))
        return r;
    if (auto r = gettupleopshelper<BOOL_t>(sets ))
        return r;
    if (auto r = gettupleopshelper<double>(sets ))
        return r;
    return std::make_unique<setitrtupleslowops>( sets );
}

std::unique_ptr<abstractops> gettupleops( const setitr* setA, const setitr* setB )
{
    return gettupleops({setA, setB});
}

std::unique_ptr<abstractops> getsetops( const setitr* setA, const setitr* setB )
{
    std::vector<const setitr*> in {setA, setB};
    return getsetops(in);
};
std::unique_ptr<abstractops> getsetop( const setitr* set ) {
    std::vector< const setitr*> in {set};
    return getsetops(in);
}




