//
// Created by peter on 2026-12-16.
//

#ifndef FLAGCALC_PAMEAS_H
#define FLAGCALC_PAMEAS_H

#include "../types/graphs.h"
#include "../evaluate/eval_formulaclass.h"

class mrecords; // multiple types of precords

class AbstractMeas;
class crit;
class meas;
class tally;
class set;
class strmeas;
class gmeas;
class uncastmeas;


using amptrs = AbstractMeas*;
/*
    std::variant<
    std::unique_ptr<crit>,
    std::unique_ptr<meas>,std::unique_ptr<tally>,
    std::unique_ptr<set>,
    std::unique_ptr<strmeas>,
    std::unique_ptr<gmeas>,
    std::unique_ptr<uncastmeas>>;
*/
struct ams
{
    measuretype t;
    amptrs a = nullptr;
};


class AbstractMeas
{
public:
    const std::string shortname;
    const std::string name;
    namedparams nps {};
    THREADINDEX_t th;
    size_t npssz = 0;
    AbstractMeas( const std::string shortnamein, const std::string namein)
        : shortname{shortnamein}, name{namein} {};
    virtual ~AbstractMeas() = default;
};

template<typename T>
class TypedAbstractMeas : public AbstractMeas
{
protected:
    mrecords* rec {};
public:


    /*
    virtual T takemeas(neighborstype* ns)
    {
        std::cout << "Error: abstract virtual ancestor method invoked (i)\n";
        T res;
        return res;
    }
    virtual T takemeas(const WORKSPACEINDEX_t idx)
    {
        std::cout << "Error: abstract virtual ancestor method invoked (ii)\n";
        T res;
        return res;
    }*/

    TypedAbstractMeas( mrecords* recin , const std::string shortnamein, const std::string namein)
        : rec{recin}, AbstractMeas(shortnamein,namein) {};

    std::vector<int> npreferences {};

    void listmeasure( std::ostream* _os ) {
        *_os << "\t\t\"" << this->shortname << "\": " << this->name;
        if (!nps.empty())
            *_os << ": takes ";
        bool first = true;
        for (auto ps : nps.params) {
            if (!first)
                *_os << ", ";
            first = false;
            *_os << "\"" << ps.first << "\" (" << measuretypenames[ps.second->t] << ")";
        }
        *_os << "\n";
    }

    void bindnamedparams()
    {
        npreferences.resize(this->nps.size());
        int i = 0;
        for (auto np : nps.params)
        {
            npreferences[i] = i;
            ++i;
        }
        npssz = nps.size();
    }
    virtual std::string getname()
    {
        return this->name;
    }
    virtual T takemeas(const WORKSPACEINDEX_t idx)
    {
        namedparams npstemp {};
        params pstemp {};
        return this->takemeas(idx, npstemp, pstemp);
    }
    virtual T takemeas(neighborstype* ns)
    {
        namedparams npstemp {};
        params pstemp {};
        return this->takemeas(ns, npstemp, pstemp);
    }
    virtual T takemeas( const WORKSPACEINDEX_t idx, const params& ps) {
        if (nps.empty())
            return takemeas(idx);
        namedparams npstemp {};
        return takemeas(idx,npstemp,ps);
    }
    virtual T takemeas( neighborstype* ns, const params& ps ) {
        if (nps.empty())
            return takemeas(ns);
        namedparams npstemp {};
        return takemeas(ns,npstemp,ps);
    }
    virtual T takemeas( neighborstype* ns, namedparams& context, const params& ps )
    {
        return takemeas(ns,ps);
    }
    virtual T takemeas( const WORKSPACEINDEX_t idx, namedparams& context, const params& ps )
    {
        return takemeas(idx,ps);
    }
    virtual T takemeas( neighborstype* ns, namedparams& context ) {
        std::cout << "Error abstract ancestor class takemeas called, name is " << this->shortname << ": " << this->name << " (i)\n";
        return {};
    }
    virtual T takemeas( const WORKSPACEINDEX_t idx, namedparams& context ) {
        std::cout << "Error abstract ancestor class takemeas called, name is " << this->shortname << ": " << this->name << " (ii)\n";
        return {};
    }

};

class meas : public TypedAbstractMeas<double>
{
public:
    meas( mrecords* recin , const std::string shortnamein, const std::string name)
        : TypedAbstractMeas<double>(recin,  shortnamein, name) {}
};

class crit : public TypedAbstractMeas<BOOL_t>
{
public:
    bool negated = false;

    std::string getname() override
    {
        return (negated ? "NOT " : "") + name;
    }
    crit( mrecords* recin , const std::string shortnamein, const std::string name)
        : TypedAbstractMeas<BOOL_t>(recin,  shortnamein, name) {}
};

class tally : public TypedAbstractMeas<LONGINT>
{
public:
    tally( mrecords* recin , const std::string shortnamein, const std::string name)
        : TypedAbstractMeas<LONGINT>(recin,  shortnamein, name) {}
};

class set : public TypedAbstractMeas<SETITR_ptr>
{
public:
    set( mrecords* recin , const std::string shortnamein, const std::string namein)
        : TypedAbstractMeas<SETITR_ptr>( recin, shortnamein, namein ) {}
    set() : TypedAbstractMeas<SETITR_ptr>( nullptr, "_abst", "_abstract (error)" ) {};
};

class strmeas : public TypedAbstractMeas<std::string*>
{
public:
    strmeas( mrecords* recin , const std::string shortnamein, const std::string namein)
        : TypedAbstractMeas<std::string*>( recin, shortnamein, namein ) {}
    strmeas() : TypedAbstractMeas<std::string*>( nullptr, "_abst", "_abstract (error)" ) {};
};

class gmeas : public TypedAbstractMeas<neighborstype*>
{
public:
    gmeas( mrecords* recin , const std::string shortnamein, const std::string name)
        : TypedAbstractMeas<neighborstype*>(recin,  shortnamein, name) {}
};

class uncastmeas : public TypedAbstractMeas<valms> {
    public:
    uncastmeas( mrecords* recin , const std::string shortnamein, const std::string name)
        : TypedAbstractMeas<valms>(recin,  shortnamein, name) {}
    uncastmeas() : TypedAbstractMeas<valms>(nullptr, "_abst", "_abstract (error)" ) {};
};




#endif //FLAGCALC_PAMEAS_H
