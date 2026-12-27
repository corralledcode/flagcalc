//
// Created by peter on 2026-12-25.
//

#ifndef FLAGCALC_SETITR_DERIVED2_H
#define FLAGCALC_SETITR_DERIVED2_H

#include "setitr_derived1.h"



template<typename T>
class setitrtuple2d : public setitrtuple<std::shared_ptr<setitrtuple<T>>>
{
public:
    valms assignvalms( setitrtuple<T>* elt ) const override
    {
        valms v; v.t = mttuple; v.seti = elt; return v;
    }
    setitrtuple2d(std::vector<std::shared_ptr<setitrtuple<T>>>& vecin) : setitrtuple<std::shared_ptr<setitrtuple<T>>>(vecin) {}
};

class setitrpaths : public setitr
{
public:
    VERTEX_t v1,v2;
    graphtype* g;
    neighborstype* ns;

    void compute() override
    {
        if (computed)
            return;
        // for (auto p : totality)
            // delete p.seti;
        totality.clear();
        std::vector<std::vector<VERTEX_t>> out {};
        pathsbetweentuples(g,ns,v1,v2,out);

        totality.resize(out.size());
        VERTEX_t j = 0;
        for (auto path : out)
        {
            totality[j].t = mttuple;
            totality[j++].seti = std::make_unique<setitrtuple<VERTEX_t>>(path);
        }
        computed = true;
        pos = -1;
    }

    setitrpaths( graphtype* gin, neighborstype* nsin, VERTEX_t v1in, VERTEX_t v2in )
        : g{gin}, ns{nsin}, v1{v1in}, v2{v2in}
    {
        generative = true;
        compute();
    }

    ~setitrpaths()
    {
        // for (auto p : totality)
            // delete p.seti;
    }

};


class setitrcyclesv : public setitr
{
public:
    VERTEX_t v;
    graphtype* g;
    neighborstype* ns;

    void compute() override
    {
        if (computed)
            return;
        // for (auto p : totality)
            // delete p.seti;
        totality.clear();
        std::vector<std::vector<VERTEX_t>> out {};
        cyclesvset(g,ns,v,out);

        // for (VERTEX_t i = 0; i < out.size(); ++i)
        // {
        // std::cout << "{";
        // for (VERTEX_t j = 0; j < out[i].size(); ++j)
        // std::cout << out[i][j] << ", ";
        // std::cout << "}" << std::endl;
        // }

        totality.resize(out.size());
        VERTEX_t j = 0;
        for (auto cycle : out)
        {
/*            std::vector<valms> pathvalms;

            pathvalms.resize(cycle.size());
            for (VERTEX_t i = 0; i < cycle.size(); ++i)
            {
                pathvalms[i].t = mtdiscrete;
                pathvalms[i].v.iv = cycle[i];
            }*/
            totality[j].t = mttuple;
            totality[j++].seti = std::make_unique<setitrtuple<VERTEX_t>>(cycle);
        }
        computed = true;
        pos = -1;
    }

    setitrcyclesv( graphtype* gin, neighborstype* nsin, VERTEX_t vin )
        : g{gin}, ns{nsin}, v{vin} {
        generative = true;
        compute();
    }

    ~setitrcyclesv()
    {
        // for (auto p : totality)
            // delete p.seti;
    }

};

class setitrcycles : public setitr
{
public:
    graphtype* g;
    neighborstype* ns;

    void compute() override
    {
        if (computed)
            return;
        // for (auto p : totality)
            // delete p.seti;
        totality.clear();
        std::vector<std::vector<VERTEX_t>> out {};
        cyclesset(g,ns,out);

        // for (VERTEX_t i = 0; i < out.size(); ++i)
        // {
        // std::cout << "{";
        // for (VERTEX_t j = 0; j < out[i].size(); ++j)
        // std::cout << out[i][j] << ", ";
        // std::cout << "}" << std::endl;
        // }

        totality.resize(out.size());
        VERTEX_t j = 0;
        for (auto cycle : out)
        {
            /* std::vector<valms> pathvalms;
            pathvalms.resize(cycle.size());
            for (VERTEX_t i = 0; i < cycle.size(); ++i)
            {
                pathvalms[i].t = mtdiscrete;
                pathvalms[i].v.iv = cycle[i];
            } */
            totality[j].t = mttuple;
            totality[j++].seti = std::make_unique<setitrtuple<VERTEX_t>>(cycle);
        }
        computed = true;
        pos = -1;
    }

    setitrcycles( graphtype* gin, neighborstype* nsin )
        : g{gin}, ns{nsin}
    {
        generative = true;
        compute();
    }

    ~setitrcycles()
    {
        // for (auto p : totality)
            // delete p.seti;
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
    size_t howmanycomputed = 0;
    setitr* currentset = {};
    std::vector<valms> currentchoice {};
    std::vector<size_t> respectivesizes {};
public:
    const setitr& supersetitr;
    void reset() override {pos = -1;}
    size_t getsize() const override {return sz;}
    bool ended() {return pos+1 >= sz;}
    valms getnext() override
    {
        if (++pos < howmanycomputed)
            return totality[pos];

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
        totality.resize(pos+1);
        totality[pos].t = mttuple;
        totality[pos].seti = std::make_unique<setitr>(std::move(currentchoice));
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
        return totality[pos];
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
        reset();
    }
    ~setitrchoicefunctions() {}

};


class setitrchoicefunctions2 : public setitr
{
protected:
    size_t numberoftuples;
    size_t sz;
    size_t howmanycomputed = 0;
    setitr* currentset;
    std::vector<valms> currentchoice {};
    std::vector<size_t> respectivesizes {};
public:
    const setitr& supersetitr;

    void reset() override {pos = -1;}
    size_t getsize() const override {return sz;}
    bool ended() {return pos+1 >= sz;}
    valms getnext() override
    {
        if (++pos < howmanycomputed)
            return totality[pos];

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
        totality.resize(pos+1);
        totality[pos].t = mttuple;
        totality[pos].seti = std::make_unique<setitr>(std::move(currentchoice));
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
        return totality[pos];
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
    size_t howmanycomputed = 0;
    setitr* currentset = {};
    std::vector<valms> currentchoice {};
public:
    void reset() override {pos = -1;}
    size_t getsize() const override {return sz;}
    bool ended() {return pos+1 >= sz;}
    valms getnext() override
    {
        if (++pos < howmanycomputed)
            return totality[pos];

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
        totality.resize(pos+1);
        totality[pos].t = mttuple;
        totality[pos].seti = std::make_unique<setitr>(std::move(currentchoice));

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
        return totality[pos];
    }

    setitrmaps(VERTEX_t fromsizein, VERTEX_t tosizein) : fromsize(fromsizein), tosize(tosizein)
    {
        t = mttuple;
        currentchoice.resize(fromsize);
        sz = pow(tosize,fromsize);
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
public:
    itrpos setA;
    const size_t supersetsize;
    int maxint;

    std::vector<size_t> posAprimes {};
    size_t size = 2;

    abstractmakesubset* subsetmaker;
    size_t getsize() const override
    {
        size_t s = setA.getsize();
        return nchoosek(s,size);
    }
    void reset() override
    {
        pos = -1;
        setA.reset();
        if (size > 0)
        {
            posAprimes.resize(size-1);
            for (EDGE_t i = 0; i+1 < size; ++i)
                posAprimes[i] = i;
        } else
        {
            posAprimes.resize(0);
        }
    }
    bool ended() override
    {
        bool res;
        if (size == 0)
            res = pos+1 >= 1;
        else
        {
            res = setA.ended();
            size_t s = setA.getsize();
            for (size_t i = 0; i+1 < size; ++i)
                res = res && (posAprimes[i] == s - size + i);
        }
        return res;
    }
    valms getnext() override
    {
        if (++pos < totality.size())
            return totality[pos];
        valms r;
        r.t = mtset;
        bool inced = false;
        while (!setA.ended() && setA.pos+1 < size)
        {
            inced = true;
            setA.getnext();
        }
        for (size_t i = 0; !inced && i+1 < size; ++i)
        {
            if (i+2 == size)
            {
                if (posAprimes[i] + 1 == setA.pos)
                    continue;
            } else
                if (posAprimes[i] + 1 == posAprimes[i+1])
                    continue;
            ++posAprimes[i];
            for (EDGE_t j = 0; j < i; ++j)
                posAprimes[j] = j;
            inced = true;
        }

        if (!inced)
        {
            setA.getnext();
            for (EDGE_t i = 0; i+1 < size; ++i)
            {
                posAprimes[i] = i;
            }
        }
        auto elts = static_cast<bool*>(malloc((maxint + 1) * sizeof(bool)));
        memset(elts, false, (maxint+1)*sizeof(bool));
        if (size > 0)
            // elts[setA.pos] = true;
            elts[subsetmaker->lookupidx(setA.pos)] = true;
        for (EDGE_t i = 0; i + 1 < size; ++i)
            elts[subsetmaker->lookupidx(posAprimes[i])] = true;
        r.seti = subsetmaker->makesubset(maxint, elts);

        totality.resize(pos+1);
        totality[pos] = r;
        return r;
    }
    setitrsizedsubset(const setitr& Ain, const size_t sizein ) : setA{Ain.getitrpos(false)}, size{sizein},
        supersetsize{Ain.getsize()}, subsetmaker{getsubsetmaker(&Ain)}
    {
        // generative = true;
        // if (Ain)
        maxint = subsetmaker->getmaxint();
        t = mtset;
        reset();

    }
    ~setitrsizedsubset() override
    {
        delete subsetmaker;
    }
};




class setitrsetpartitions : public setitr
{
public:
    itrpos setA;
    const size_t supersetsize;

    bool endedvar;
    std::vector<VERTEX_t> sequence {};
    std::vector<std::unique_ptr<setitr>> subsets {};

    abstractmakesubset* subsetmaker;

    int maxint;


    void codesubsets() {
        subsets.resize(supersetsize);
        const size_t num_words = (static_cast<size_t>(maxint) >> 6) + 1;

        VERTEX_t max = 0;
        for (VERTEX_t i = 0; i < supersetsize; ++i)
        {
            auto elts = std::make_shared<uint64_t[]>(num_words); // C++20 zero-initializes all words
            for (VERTEX_t j = 0; j < supersetsize; ++j)
            {
                if (sequence[j] == i)
                {
                    const auto idx = subsetmaker->lookupidx(j);
                    elts[idx >> 6] |= (uint64_t{1} << (idx & 63));
                }
                if (max < sequence[j])
                    max = sequence[j];
            }
            subsets[i] = subsetmaker->makesubset(maxint, elts);
            subsets[i]->reset();
        }
        subsets.resize(max + 1);
    }



    /*
    void codesubsets() {
        subsets.resize(supersetsize);

        VERTEX_t max = 0;
        for (VERTEX_t i = 0; i < supersetsize; ++i)
        {
            // subsets[i] = new setitrsubset(setA);
            auto elts = new bool[maxint+1];
            memset(elts, false, (maxint+1)*sizeof(bool));
            for (VERTEX_t j = 0; j < supersetsize; ++j)
            {
                // elts[j] = sequence[j] == i;
                elts[subsetmaker->lookupidx(j)] = sequence[j] == i;
                // subsets[i]->itrint->elts[j] = sequence[j] == i;
                max = max < sequence[j] ? sequence[j] : max;
            }
            subsets[i] = subsetmaker->makesubset(maxint, elts);
            subsets[i]->reset();
        }
        subsets.resize(max+1);

    }*/

    size_t getsize() const override
    {
        size_t s = setA.getsize();
        return bellNumber(s);
    }

    void reset() override
    {
        pos = -1;
    }
    bool ended() override
    {
        return endedvar;
    }
    valms getnext() override
    {
        if (pos+1 < totality.size())
            return totality[++pos];
        ++pos;
        if (!endedvar)
        {
            codesubsets();
            std::vector<valms> tot {};
            for (auto& s : subsets)
            {
                valms v;
                v.t = mtset;
                v.seti = std::move(s);
                tot.push_back(std::move(v));
            }
            totality.resize(pos+1);
            valms u;
            u.t = mtset;
            u.seti = std::make_unique<setitr>(tot);
            totality[pos] = u;

            EDGE_t j = supersetsize;
            bool incrementable = false;
            endedvar = false;
            while (j > 1 && !incrementable)
            {
                --j;
                int i = j-1;
                while (!incrementable && i >= 0)
                    incrementable = sequence[j] <= sequence[i--];
            }
            if (incrementable)
            {
                sequence[j]++;
                for (int k = j+1; k < supersetsize; ++k)
                    sequence[k] = 0;

            } else
                endedvar = true;
            return totality[pos];
        }
        std::cerr << "setitrsetpartitions: ended\n";
        valms v;
        v.t = mtset;
        v.seti = std::make_unique<setitr>();
        return v;
    }

    setitrsetpartitions(const setitr* Ain ) : setA{Ain->getitrpos(false)},
    subsetmaker{Ain ? getsubsetmaker(Ain) : nullptr}, supersetsize(Ain ? Ain->getsize() : 0)
    {
        generative = true;
        reset();
        maxint = subsetmaker->getmaxint();
    }


    ~setitrsetpartitions()
    {
        // setA.parent->decusecount();
        // delete setA;
        // for (auto s : subsets)
        // {
            // delete s;
        // }
        // subsets.clear();
        delete subsetmaker;
        // for (auto t : totality) // this is handled by ~setitr() above
            // delete t.seti;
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

class setitrsetnpartitions : public setitr
{
protected:
    itrpos setA;
    abstractmakesubset* subsetmaker;
    int maxint;
    int supersetsize;
    const size_t numberofpartitions;
    bool computed = false;
    bool endedvar = false;
    std::vector<std::unique_ptr<setitr>> subsets {};
    std::vector<EDGE_t> sequence {};
public:

    size_t getsize() const override
    {
        auto sz1 = setA.getsize();
        return stirling(supersetsize,numberofpartitions);
    }

    void reset() override
    {
        pos = -1;
        supersetsize = setA.getsize();
        setA.reset();
        computed = false;
        totality.clear();
        endedvar = supersetsize == 0 || numberofpartitions == 0;
        sequence.resize(supersetsize);
        for (VERTEX_t i = 0; i < supersetsize; ++i)
            sequence[i] = 0;
        subsets.clear();
    }
    bool ended() override
    {
        return endedvar;
    }


    void codesubsets() {
        subsets.resize(supersetsize);
        const size_t num_words = (static_cast<size_t>(maxint) >> 6) + 1;

        int max = 0;
        for (EDGE_t i = 0; i < supersetsize; ++i)
        {
            auto elts = std::make_shared<uint64_t[]>(num_words); // Automatically zero-initialized in C++20
            for (EDGE_t j = 0; j < supersetsize; ++j)
            {
                if (sequence[j] == i)
                {
                    const auto idx = subsetmaker->lookupidx(j);
                    elts[idx >> 6] |= (uint64_t{1} << (idx & 63));
                }
                if (max < sequence[j])
                    max = sequence[j];
            }
            subsets[i] = subsetmaker->makesubset(maxint, std::move(elts));
            subsets[i]->reset();
        }
        subsets.resize(max + 1);
    }

/*

    void codesubsets() {
        subsets.resize(supersetsize);

        int max = 0;
        for (EDGE_t i = 0; i < supersetsize; ++i)
        {
            // subsets[i] = new setitrsubset(setA);
            auto elts = new bool[maxint+1];
            memset(elts, false, (maxint+1)*sizeof(bool));
            for (EDGE_t j = 0; j < supersetsize; ++j)
            {
                // elts[j] = sequence[j] == i;
                elts[subsetmaker->lookupidx(j)] = sequence[j] == i;
                // subsets[i]->itrint->elts[j] = sequence[j] == i;
                max = max < sequence[j] ? sequence[j] : max;
            }
            subsets[i] = subsetmaker->makesubset(maxint, elts);
            subsets[i]->reset();
        }
        subsets.resize(max+1);
    }
*/

    valms getnext() override
    {
        if (!computed && !endedvar)
        {
            std::vector<std::vector<size_t>> currentPartitions {};
            std::vector<std::vector<std::vector<size_t>>> nPartitions {};
            getnPartitions(supersetsize, 0,numberofpartitions,currentPartitions,nPartitions);
            subsets.resize(nPartitions.size());
            totality.resize(nPartitions.size());
            for (int p = 0; p < nPartitions.size(); ++p)
            {
                for (EDGE_t i = 0; i < nPartitions[p].size(); ++i)
                {
                    for (EDGE_t j = 0; j < nPartitions[p][i].size(); ++j)
                    {
                        sequence[nPartitions[p][i][j]] = i;
                    }

                }
                codesubsets();

                std::vector<valms> tot {};
                for (auto& s : subsets)
                {
                    valms v;
                    v.t = mtset;
                    v.seti = std::move(s);
                    tot.push_back(std::move(v));
                }
                valms u;
                u.t = mtset;
                u.seti = std::make_unique<setitr>(tot);
                totality[p] = u;
            }

            computed = true;
        }
        if (pos+1 < totality.size())
        {
            endedvar = pos+2 >= totality.size();
            return totality[++pos];
        }
        ++pos;
        std::cerr << "setitrsetnpartitions: ended\n";
        endedvar = true;
        valms v;
        v.t = mtset;
        v.seti = std::make_unique<setitrint>(0);
        return v;
    }

    setitrsetnpartitions(const setitr* Ain, const size_t numberofpartitionsin ) : setA{Ain->getitrpos(false)},
    subsetmaker{Ain ? getsubsetmaker(Ain) : nullptr}, numberofpartitions{numberofpartitionsin}
    {
        generative = true;
        reset();
        maxint = subsetmaker->getmaxint();
    }

    ~setitrsetnpartitions()
    {
        delete subsetmaker;
    }
};



#endif //FLAGCALC_SETITR_DERIVED2_H