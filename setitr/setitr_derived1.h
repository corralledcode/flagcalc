//
// Created by peter on 2026-12-25.
//

#ifndef FLAGCALC_SETITR_DERIVED1_H
#define FLAGCALC_SETITR_DERIVED1_H


#include "setitr_derived0.h"

class setitrtupleappend : public setitr {
public:
    const setitr* setA;
    const setitr* setB;
    public:
    size_t getsize() const override
    {
        return setA->getsize() + setB->getsize();
    }
    void compute() const override
    {
        auto Aitr = setA->getitrpos(false);
        auto Bitr = setB->getitrpos(false);
        pos = -1;
        std::vector<valms> temp {};
        // totality.clear();
        while (!Aitr.ended())
        {
            temp.push_back(Aitr.getnext());
            // claimset(temp.back());
            // totality.push_back(Aitr.getnext());
        }
        while (!Bitr.ended())
        {
            temp.push_back(Bitr.getnext());
            // claimset(temp.back());
        }
        totality.resize(temp.size());
        for (VERTEX_t i = 0; i < temp.size(); i++)
            totality[i] = &temp[i];
        computed = true;
        reset();
        // delete Aitr;
        // delete Bitr;
    }
    setitrtupleappend(const setitr* a, const setitr* b) : setA{a}, setB{b}
    {
        reset();
        compute();
    }
};

class setitrunion : public setitr
{
    SETITR_ptr setA;
    SETITR_ptr setB;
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
        if (setA) setA->compute();
        if (setB) setB->compute();
        totality.clear();
        auto Bitr = setB->getitrpos(false);
        pos = -1;
        // totality.clear();
        if (setA)
        {
            auto Aitr = setA->getitrpos(false);
            while (!Aitr.ended())
            {
                totality.push_back(&Aitr.getnext());
                // totality.push_back(Aitr.getnext());
                // claimset(temp.back());
            }
        }
        if (setB)
        {
            while (!Bitr.ended())
            {
                bool found = false;
                const valms& v = Bitr.getnext();

                for (VERTEX_t i = 0; !found && i < totality.size(); i++)
                    found = mtareequalgenerous(*totality[i], v);
                if (!found) {
                    // claimset(v);
                    totality.push_back(&v);
                }
            }
        }
        computed = true;
        sz = totality.size();
        sizecomputed = true;
        reset();
    }

    setitrunion(SETITR_ptr a, SETITR_ptr b) : setA{std::move(a)}, setB{std::move(b)} {};
    ~setitrunion() override {destroy_setitr(setA); destroy_setitr(setB);}
};

class setitrpluralunion : public setitr
{
    std::vector<setitr*> sets;
public:
    size_t getsize() const override
    {
        if (!computed)
            compute();
        return sz;
    }
    void compute() const override
    {
        std::vector<valms> temp {};
        for (auto s : sets)
        {
            auto itr = s->getitrpos(false);
            while (!itr.ended())
            {
                bool found = false;
                valms v = itr.getnext();
                for (VERTEX_t i = 0; !found && i < temp.size(); i++)
                    found = mtareequalgenerous(temp[i], v);
                if (!found) {
                    // claimset(v);
                    temp.push_back(v);
                }
            }
            // // delete itr;
        }
        totality.resize(temp.size());
        for (VERTEX_t i = 0; i < temp.size(); i++)
            totality[i] = &temp[i];
        computed = true;
        sz = temp.size();
        sizecomputed = true;
        reset();
    }

    setitrpluralunion(std::vector<setitr*> setsin) : sets{std::move(setsin)}
    {
        compute();
    };

};



class setitrdupeunion : public setitr
{
    public:
    const setitr* setA;
    const setitr* setB;
    // std::shared_ptr<setitr> setA;
    // std::shared_ptr<setitr> setB;

    size_t getsize() const override
    {
        if (!sizecomputed)
        {
            sz = setA->getsize() + setB->getsize();
            sizecomputed = true;
        }
        return sz;
    }
    void compute() const override
    {
        auto Aitr = setA->getitrpos(false);
        auto Bitr = setB->getitrpos(false);
        pos = -1;
        std::vector<valms> temp {};
        // totality.clear();
        while (!Aitr.ended())
        {
            temp.push_back(Aitr.getnext());
            // totality.push_back(Aitr.getnext());
        }
        while (!Bitr.ended())
        {
            temp.push_back(Bitr.getnext());
        }

        totality.resize(temp.size());
        for (VERTEX_t i = 0; i < temp.size(); i++)
            totality[i] = &temp[i];
        sz = totality.size();
        sizecomputed = true;
        computed = true;
        reset();
        // delete Aitr;
        // delete Bitr;
    }



    setitrdupeunion(const setitrdupeunion& other)
     : setitr(other),
       setA{other.setA},
       setB{other.setB}
    // , other_member{other.other_member} ...
    {}

    ~setitrdupeunion() override {delete setA; delete setB;}

    SETITR_ptr clone() const override
    {
        return make_setitr<setitrdupeunion>(*this);
    }

    setitrdupeunion(const setitr* a, const setitr* b) : setA{a}, setB{b} {};

};

class setitrpluraldupeunion : public setitr
{
protected:
    std::vector<setitr*> sets;
public:
    size_t getsize() const override
    {
        if (!computed)
            compute();
        return sz;
    }
    void compute() const override
    {
        std::vector<valms> temp {};
        for (auto s : sets)
        {
            auto itr = s->getitrpos(false);
            while (!itr.ended())
            {
                valms v = itr.getnext();
                temp.push_back(v);
            }
            // // delete itr;
        }
        totality.resize(temp.size());
        for (VERTEX_t i = 0; i < temp.size(); i++)
            totality[i] = &temp[i];
        computed = true;
        sz = totality.size();
        reset();
    }

    setitrpluraldupeunion(std::vector<setitr*> setsin) : sets{std::move(setsin)}
    {
        compute();
    };


};



class setitrintersection : public setitr
{
public:
    setitr* setA;
    setitr* setB;
    size_t getsize() const override
    {
        if (!computed)
            compute();
        return sz;
    }
    void compute() const override
    {
        auto Aitr = setA->getitrpos(false);
        auto Bitr = setB->getitrpos(false);
        pos = -1;
        std::vector<valms> temp {};
        std::vector<valms> temp2 {};
        // totality.clear();
        while (!Aitr.ended())
        {
            temp.push_back(Aitr.getnext());
        }
        while (!Bitr.ended())
        {
            bool found = false;
            valms v = Bitr.getnext();
            for (VERTEX_t i = 0; !found && i < temp.size(); i++)
                found = found || mtareequalgenerous(temp[i], v);
            /*
                if (v.t == temp[i].t)
                    if (v.t == mtbool || v.t == mtdiscrete || v.t == mtcontinuous)
                        found = found || v == temp[i];
                    else
                        if (v.t == mtset)
                        {
                            auto tmpitr1 = v.seti->getitrpos(false);
                            auto tmpitr2 = temp[i].seti->getitrpos(false);
                            found = found || (setsubseteq( tmpitr1, tmpitr2) && setsubseteq( tmpitr2, tmpitr1 ));
                            delete tmpitr1;
                            delete tmpitr2;
                        } else
                            if (v.t == mttuple)
                            {
                                auto tmpitr1 = v.seti->getitrpos(false);
                                auto tmpitr2 = temp[i].seti->getitrpos(false);
                                found = found || tupleeq( tmpitr1, tmpitr2);
                                delete tmpitr1;
                                delete tmpitr2;

                            }
                            else
                                std::cout << "Unsupported type " << v.t << " in setitrintersection\n";
                */
            if (found)
                temp2.push_back(v);
        }
        totality.resize(temp2.size());
        for (VERTEX_t i = 0; i < temp2.size(); i++)
            totality[i] = &temp2[i];
        computed = true;
        sz = totality.size();
        reset();
        // delete Aitr;
        // delete Bitr;
    }

    setitrintersection(SETITR_ptr a, SETITR_ptr b)
        : setA{a}, setB{b} {};

    setitrintersection(const setitrintersection& other)
     : setitr(other),
       setA{other.setA},
       setB{other.setB}
    // , other_member{other.other_member} ...
    {}

    ~setitrintersection() override {delete setA; delete setB;}

    SETITR_ptr clone() const override
    {
        return make_setitr<setitrintersection>(*this);
    }


};

class setitrpluralintersection : public setitr
{
public:
    std::vector<SETITR_ptr> sets {};
    void compute() const override
    {
        totality.clear();
        std::vector<valms> temp {};
        if (sets.size() == 0)
            return;
        auto itr = sets[0]->getitrpos(false);
        while (!itr.ended())
            temp.push_back(itr.getnext());
        // delete itr;
        std::vector<valms> temp2 = temp;
        for (VERTEX_t i = 1; i < sets.size(); i++)
        {
            temp2.clear();
            auto itr2 = sets[i]->getitrpos(false);
            while (!itr2.ended())
            {
                bool found = false;
                valms v = itr2.getnext();
                for (VERTEX_t i = 0; !found && i < temp.size(); i++)
                    found = found || mtareequalgenerous(temp[i], v);
                if (found)
                    temp2.push_back(v);
            }
            // delete itr2;
            temp = temp2;
        }
        totality.resize(temp2.size());
        for (VERTEX_t i = 0; i < temp2.size(); i++)
            totality[i] = &temp2[i];
        computed = true;
        reset();
    }

    setitrpluralintersection(std::vector<SETITR_ptr> setsin) : sets{std::move(setsin)}
    {
        reset();
        compute();
    };

};



class setitrsetminus : public setitr
{
    public:
    const setitr* setA;
    const setitr* setB;
    void compute() const override
    {
        auto Aitr = setA->getitrpos(false);
        auto Bitr = setB->getitrpos(false);
        pos = -1;
        totality.clear();
        std::vector<valms> temp {};
        while (!Aitr.ended())
        {
            bool found = false;
            valms v = Aitr.getnext();
            Bitr.reset();
            while (!found && !Bitr.ended()) {
                valms omitv = Bitr.getnext();
                found = found || mtareequal(v,omitv);
            }
            if (!found)
                temp.push_back(v);
        }
        totality.resize(temp.size());
        for (VERTEX_t i = 0; i < temp.size(); i++)
            totality[i] = &temp[i];
        computed = true;
        reset();
        // delete Aitr;
        // delete Bitr;
    }

    setitrsetminus(const setitr* a, const setitr* b) : setA{a}, setB{b}
    {
        reset();
        compute();
    };

};


class setitrsetxor : public setitr
{
public:
    const setitr* setA;
    const setitr* setB;
    void compute() const override
    {
        auto Aitr = setA->getitrpos(false);
        auto Bitr = setB->getitrpos(false);
        pos = -1;
        std::vector<valms> temp {};
        std::vector<valms> tempA {};
        std::vector<valms> tempB {};
        while (!Aitr.ended())
            tempA.push_back(Aitr.getnext());
        while (!Bitr.ended())
            tempB.push_back(Bitr.getnext());
        for (VERTEX_t i = 0; i < tempB.size(); i++)
        {
            valms v = tempB[i];
            bool found = false;
            int j = 0;
            while (!found && j < tempA.size()) {
                valms omitv = tempA[j++];
                found = found || mtareequal(v, omitv);
                /*
                if (v.t == omitv.t)
                    switch (v.t) {
                        case mtbool:
                        case mtdiscrete:
                        case mtcontinuous:
                        found = found || v == omitv;
                        break;
                        case mtset: {
                            auto tmpitr1 = v.seti->getitrpos(false);
                            auto tmpitr2 = omitv.seti->getitrpos(false);
                            found = found || (setsubseteq( tmpitr1, tmpitr2) && setsubseteq( tmpitr2, tmpitr1 ));
                            delete tmpitr1;
                            delete tmpitr2;
                            break;}
                        case mttuple: {
                            auto tmpitr1 = v.seti->getitrpos(false);
                            auto tmpitr2 = omitv.seti->getitrpos(false);
                            found = found || tupleeq( tmpitr1, tmpitr2);
                            delete tmpitr1;
                            delete tmpitr2;
                            break;}
                        default:
                            std::cout << "Unsupported type " << v.t << " in setitrunion\n";
                    }
                */
            }
            if (!found)
                temp.push_back(v);
            else
                tempA.erase(tempA.begin() + j - 1);
        }
        for (auto v2 : tempA)
            temp.push_back(v2);
        totality.clear();
        for (auto v : temp)
            totality.push_back(&v);
        computed = true;
        reset();
        // delete Aitr;
        // delete Bitr;
    }

    setitrsetxor(const setitr* a, const setitr* b) : setA{a}, setB{b}
    {
        compute();
    }

};


class setitrsubsegment : public setitr
{
public:
    itrpos& superset;
    EDGE_t start, stop;
    // int cutoff;
    void setsuperset( itrpos& supersetposin )
    {
        superset = supersetposin;
        reset();
    }
    size_t getsize() const override
    {
        return stop - start;
        // return cutoff >= 0 ? cutoff : 0;
    }
    const valms& getnext() const override
    {
        valms res;
        if (++pos < totality.size())
            return *totality[pos];
        if (pos >= stop-start) {
            std::cout << "indexing beyond subsegment\n";
            res.t = mtbool;
            res.v.bv = false;
            return res;
        }
        res = superset.getnext();
        totality.resize(pos + 1);
        if (pos >= 0)
            totality[pos] = &res;
        return res;
    }
    void reset() const override
    {
        pos = -1;
    }
    bool ended() const override
    {
        return pos + 1 >= stop - start;
        // return pos + 1 >= cutoff;
    }
    setitrsubsegment(itrpos& supersetin, const size_t startin, const size_t stopin) : superset{supersetin},
    start{startin}, stop{stopin}
    {
        if (stop < start)
            std::cout << "setitrsubsegment called with stop < start\n";
        t = superset.parent->t;
        pos = -1;
        totality.resize(0);
        reset();
    };
    ~setitrsubsegment() override {}
    SETITR_ptr clone() const override {
        return make_setitr<setitrsubsegment>(superset,start,stop);
    }

};
class setitrreverse : public setitr
{
public:
    mutable itrpos superset;
    void setsuperset( itrpos& supersetposin )
    {
        superset = supersetposin;
        reset();
    }
    size_t getsize() const override
    {
        return superset.getsize();
    }
    const valms& getnext() const  override
    {
        valms res;
        if (++pos < totality.size())
            return *totality[pos];
        if (pos >= getsize()) {
            std::cout << "indexing beyond reversed tuple\n";
            res.t = mtbool;
            res.v.bv = false;
            return res;
        }
        std::cout << "Error reversing tuple\n";
        res.t = mtbool;
        res.v.bv = false;
        return res;
        return res;
    }
    void reset() const override
    {
        superset.reset();
        pos = -1;
        size_t sz = getsize();
        totality.resize(sz);
        for (EDGE_t i = 0; i < sz; ++i)
            totality[sz-i-1] = &superset.getnext();
    }
    bool ended() const override
    {
        return pos + 1 >= getsize();
    }
    setitrreverse(itrpos& supersetin) : superset{supersetin}
    {
        t = superset.parent->t;
        pos = -1;
        totality.resize(0);
        reset();
    };
    ~setitrreverse() override {}
};







#endif //FLAGCALC_SETITR_DERIVED1_H
