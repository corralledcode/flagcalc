//
// Created by peter on 2026-12-25.
//

#ifndef FLAGCALC_SENTENTIAL_MEASURES_H
#define FLAGCALC_SENTENTIAL_MEASURES_H

#include "meas.h"
#include "../evaluate/eval_records.h"

class
setitrformulae : public setitr
{
protected:
    WORKSPACEINDEX_t idx;
public:

    size_t size;
    std::shared_ptr<evalmformula> ef;
    mrecords* rec;
    std::vector<formulaclass*> formulae;
    mutable namedparams nps;
    THREADINDEX_t threadnumber;
    THREADINDEX_t threadcount;

    virtual size_t getsize() const override {return formulae.size();}

    void compute() const override
    {
        if (computed)
            return;

        totality.clear();
        owned_totality.clear();
        pos = -1;

        while (!ended()) {
            getnext();
        }

        reset();
        computed = true;
    }

    bool ended() const override
    {
        return pos + 1 >= static_cast<LONGINT>(getsize());
    }

    const valms& getnext() const override
    {
        ++pos;
        if (pos >= 0 && static_cast<size_t>(pos) >= getsize()) {
            static const valms zero_val = [] {
                valms v;
                v.t = mtdiscrete;
                v.v.iv = 0;
                return v;
            }();
            return zero_val;
        }

        if (static_cast<size_t>(pos) >= totality.size()) {
            if (!ef) {
                static const valms empty_val{};
                return empty_val;
            }

            // Reserve full capacity upfront so owned_totality never reallocates
            if (owned_totality.capacity() == 0) {
                const size_t total = getsize();
                owned_totality.reserve(total);
                totality.reserve(total);
            }

            owned_totality.resize(static_cast<size_t>(pos) + 1);
            totality.resize(static_cast<size_t>(pos) + 1);

            owned_totality[pos] = ef->eval(*formulae[pos], nps, threadnumber);
            totality[pos] = &owned_totality[pos];
        }

        return *totality[pos];
    }

    setitrformulae( mrecords* recin, const WORKSPACEINDEX_t idxin, const std::vector<formulaclass*>& fcin, const namedparams& npsin,
        const THREADINDEX_t threadcountin, const THREADINDEX_t threadnumberin )
        : formulae{fcin}, rec{recin}, nps{npsin}, threadcount{threadcountin}, threadnumber{threadnumberin}, idx{idxin},
            ef{std::make_unique<evalmformula>(evalmformula(recin,idxin))}
    {
        t = mtset;
        ef->setthreadcountforeval(threadcount);
        compute();
        reset();
        // to do... search the fcin for unbound variables, and compute now if any are found
        // int n = 0;
        // bool variablefound = false;
        // while (n < fcin.size() && !variablefound)
            // variablefound = searchfcforvariable(fcin[n++]);
        // if (variablefound)
            // while (!ended())
                // getnext();
    }

    ~setitrformulae() {}

    // Add a private/protected copy constructor (or helper constructor) that skips re-evaluation:
    setitrformulae(const setitrformulae& other)
    : setitr(other), // Copies base class members (t, totality, pos, etc.)
      size(other.size),
      ef(other.ef),
      rec(other.rec),
      formulae(other.formulae),
      nps(other.nps),
      threadnumber(other.threadnumber),
      threadcount(other.threadcount)
    {
        // t = other.t;
        // totality = other.totality; // Deep-copies every valms (and its nested seti->clone())!
        // pos = -1;
        // reset(); // Start fresh at pos = -1 (totality is already copied by setitr(other))
    }
    SETITR_ptr clone() const override {
        return make_setitr<setitrformulae>(*this);
    }


};


class sentofcrit : public crit
{
public:
    std::unique_ptr<formulaclass> formulae;

    bool takemeas( neighborstype* ns, const params& ps ) override {
        auto ef = new evalmformula(rec,ns);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.emplace_back(nps[i++].first,n);

        const valms r = ef->eval(*formulae, context);
        delete ef;
        bool out;
        mtconverttobool(r,out);
        return out;
    }

    bool takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        auto ef = new evalmformula(rec,idx);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.emplace_back(nps[i++].first,n);

        const valms r = ef->eval(*formulae, context);
        delete ef;
        bool out;
        mtconverttobool(r,out);
        return out;
    }

    sentofcrit( mrecords* recin , const std::vector<int>& litnumpsin,
                const std::vector<measuretype>& littypesin, const std::vector<std::string>& litnamesin,
                const namedparams& npsin, const std::string& fstr, const std::string shortnamein = "" )
        : crit( recin,  shortnamein == "" ? "sn" : shortnamein, "Sentence " + fstr )
    {
        nps = npsin;
        bindnamedparams();
        formulae.reset(parseformula(fstr,litnumpsin,littypesin,litnamesin,nps, &global_fnptrs));
    };

    ~sentofcrit() {
        // delete fc;
    }

};


class formmeas : public meas
{
public:
    std::unique_ptr<formulaclass> fc;


    double takemeas( neighborstype* ns, const params& ps ) override {
        auto ef = new evalmformula(rec,ns);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.emplace_back(nps[i++].first,n);

        const valms r = ef->eval(*fc, context);
        delete ef;
        double out;
        mtconverttocontinuous(r,out);
        return out;
    }

    double takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        auto ef = new evalmformula(rec,idx);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.emplace_back(nps[i++].first,n);

        const valms r = ef->eval(*fc, context);
        delete ef;
        double out;
        mtconverttocontinuous(r,out);
        return out;
    }

    formmeas( mrecords* recin , const std::vector<int>& litnumpsin, const std::vector<measuretype>& littypesin,
        const std::vector<std::string>& litnamesin,
        const namedparams& npsin, const std::string& fstr, const std::string shortnamein = "" )
        : meas( recin,  shortnamein == "" ? "fm" : shortnamein, "Formula " + fstr )
    {
        nps = npsin;
        bindnamedparams();
        fc.reset(parseformula(fstr,litnumpsin,littypesin,litnamesin,nps, &global_fnptrs));
    }
    ~formmeas() {
        // delete fc;
    }
};


class formtally : public tally
{
public:
    std::unique_ptr<formulaclass> fc;


    LONGINT takemeas( neighborstype* ns, const params& ps ) override {
        auto ef = new evalmformula(rec,ns);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.emplace_back(nps[i++].first,n);

        const valms r = ef->eval(*fc, context);
        delete ef;
        LONGINT out;
        mtconverttodiscrete(r,out);
        return out;
    }

    LONGINT takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        auto ef = new evalmformula(rec,idx);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.emplace_back(nps[i++].first,n);

        const valms r = ef->eval(*fc, context);
        delete ef;
        LONGINT out;
        mtconverttodiscrete(r,out);
        return out;
    }

    formtally( mrecords* recin , const std::vector<int>& litnumpsin,
        const std::vector<measuretype>& littypesin, const std::vector<std::string>& litnamesin,
        const namedparams& npsin, const std::string& fstr, const std::string shortnamein = "" )
            : tally( recin,  shortnamein == "" ? "ft" : shortnamein, "Int-valued formula " + fstr ) {
        nps = npsin;
        bindnamedparams();
        fc.reset(parseformula(fstr,litnumpsin,littypesin,litnamesin,nps,&global_fnptrs));
    }

    ~formtally() {}

};


class formset : public set
{
public:
    std::unique_ptr<formulaclass> fc;
    SETITR_ptr takemeas( neighborstype* ns, const params& ps ) override {
        auto ef = new evalmformula(rec,ns);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.emplace_back(nps[i++].first,n);

        valms r = ef->eval(*fc, context);
        delete ef;
        return mtconverttoset_own(std::move(r));
    }

    SETITR_ptr takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        auto ef = new evalmformula(rec,idx);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.emplace_back(nps[i++].first,n);

        valms r = ef->eval(*fc, context);
        delete ef;
        return mtconverttoset_own(std::move(r));
    }

    formset( mrecords* recin , const std::vector<int>& litnumpsin,
        const std::vector<measuretype>& littypesin, const std::vector<std::string>& litnamesin,
        const namedparams& npsin, const std::string& fstr, const std::string shortnamein = "")
            : set( recin,  shortnamein == "" ? "ens" : shortnamein, "Set-valued formula " + fstr ) {
        nps = npsin;
        bindnamedparams();
        fc.reset(parseformula(fstr,litnumpsin,littypesin,litnamesin,nps, &global_fnptrs));
    } // known bug: -a e=V e=st(V) crashes with error unknown "st", so changed "st" lines above to "ens"

    ~formset() = default;

};


class formtuple : public set
{
public:
    std::unique_ptr<formulaclass> fc;


    SETITR_ptr takemeas( neighborstype* ns, const params& ps ) override {
        auto ef = new evalmformula(rec,ns);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.emplace_back(nps[i++].first,n);

        const valms r = ef->eval(*fc, context);
        delete ef;
        SETITR_ptr out;
        mtconverttotuple(r,out);
        return out;
    }

    SETITR_ptr takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        auto ef = new evalmformula(rec,idx);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.push_back({nps[i++].first,n});

        const valms r = ef->eval(*fc, context);
        delete ef;
        SETITR_ptr out;
        mtconverttotuple(r,out);
        return out;
    }

    formtuple( mrecords* recin , const std::vector<int>& litnumpsin,
                const std::vector<measuretype>& littypesin, const std::vector<std::string>& litnamesin,
                const namedparams& npsin,
                const std::string& fstr, const std::string shortnamein = "" )
        : set( recin,  shortnamein == "" ? "fp" : shortnamein, "Tuple-valued formula " + fstr)
    {
        nps = npsin;
        bindnamedparams();
        fc.reset(parseformula(fstr,litnumpsin,littypesin,litnamesin,nps, &global_fnptrs));
    };

    ~formtuple() = default;
};


class formstring : public strmeas
{
public:
    std::unique_ptr<formulaclass> fc;

    std::string* takemeas( neighborstype* ns, const params& ps ) override {
        auto ef = new evalmformula(rec,ns);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.emplace_back(nps[i++].first,n);

        const valms r = ef->eval(*fc, context);
        delete ef;
        std::string* out;
        mtconverttostring(r,out);
        return out;
    }

    std::string* takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        auto ef = new evalmformula(rec,idx);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.emplace_back(nps[i++].first,n);

        const valms r = ef->eval(*fc, context);
        delete ef;
        std::string* out;
        mtconverttostring(r,out);
        return out;
    }
    // Prevent accidental shallow copies that would call `delete fc` twice:
    formstring(const formstring&) = delete;
    formstring& operator=(const formstring&) = delete;
    formstring(formstring&&) = default;
    formstring& operator=(formstring&&) = default;

    formstring( mrecords* recin , const std::vector<int>& litnumpsin,
                const std::vector<measuretype>& littypesin, const std::vector<std::string>& litnamesin,
                const namedparams& npsin,
                const std::string& fstr, const std::string shortnamein = "" )
        : strmeas( recin,  shortnamein == "" ? "fr" : shortnamein, "String-valued formula " + fstr)
    {
        nps = npsin;
        bindnamedparams();
        fc.reset(parseformula(fstr,litnumpsin,littypesin,litnamesin,nps, &global_fnptrs));
    };

};


class formgraph : public gmeas
{
public:
    std::unique_ptr<formulaclass> fc;

    neighborstype* takemeas( neighborstype* ns, const params& ps ) override {
        auto ef = new evalmformula(rec,ns);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.emplace_back(nps[i++].first,n);

        const valms r = ef->eval(*fc, context);
        delete ef;
        neighborstype* out;
        mtconverttograph(r,out);
        return out;
    }

    neighborstype* takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        auto ef = new evalmformula(rec,idx);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.emplace_back(nps[i++].first,n);

        const valms r = ef->eval(*fc, context);
        delete ef;
        neighborstype* out;
        mtconverttograph(r,out);
        return out;
    }

    formgraph( mrecords* recin , const std::vector<int>& litnumpsin,
                const std::vector<measuretype>& littypesin, const std::vector<std::string>& litnamesin,
                const namedparams& npsin, const std::string& fstr, const std::string shortnamein = "" )
        : gmeas( recin,  shortnamein == "" ? "fg" : shortnamein, "Graph-valued formula " + fstr )
    {
        nps = npsin;
        bindnamedparams();
        fc.reset(parseformula(fstr,litnumpsin,littypesin,litnamesin,nps, &global_fnptrs));
    };
    ~formgraph() = default;
};




#endif //FLAGCALC_SENTENTIAL_MEASURES_H