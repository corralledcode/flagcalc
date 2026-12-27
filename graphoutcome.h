//
// Created by peterglenn on 6/25/24.
//

#ifndef GRAPHOUTCOMEITEM_H
#define GRAPHOUTCOMEITEM_H

#include "workspace.h"
#include "asymp.h"

template<typename T>
class graphoutcome;



class graphitem : public abstractgraphitem {
public:
    std::vector<graphoutcome<LONGINT>*> intitems {};
    std::vector<graphoutcome<bool>*> boolitems {};
    std::vector<graphoutcome<double>*> doubleitems {};
    std::vector<graphoutcome<std::unique_ptr<setitr>>*> setitems {};
    std::vector<graphoutcome<std::unique_ptr<setitr>>*> tupleitems {};
    std::vector<graphoutcome<std::string*>*> stringitems {};
    std::vector<graphoutcome<neighborstype*>*> graphitems {};
    std::vector<graphoutcome<uncastmeas*>*> uncastitems {};


    graphitem() : abstractgraphitem() {
        classname = "GRAPH";
        g = nullptr;
        ns= nullptr;
        verbositylevel = VERBOSE_LISTGRAPHS;
    }


    void osmachinereadablegraph(std::ostream &os);
    ~graphitem() {
        for (auto io : intitems) {
            delete &io;
        }
        for (auto bo : boolitems) {
            delete &bo;
        }
        for (auto fo : doubleitems)
        {
            delete &fo;
        }
        for (auto so : setitems) {
            delete &so;
        }
        for (auto to : tupleitems) {
            delete &to;
        }
        for (auto ro : stringitems) {
            delete &ro;
        }
        for (auto go : graphitems) {
            delete &go;
        }
        // for (auto* uo : uncastitems) {
            // delete uo;
        // } // tedious, just need a moment to get things declared in correct order


    }

};


template <typename T>
class graphoutcome {
public:
    T value;
    graphitem* gi;
    graphoutcome(graphitem* giin, T newvalue) :value{std::move(newvalue)}, gi{giin} {}
    virtual std::string name() {return "_abstract";}
    virtual std::string longname() {return "_abstractlongname";}


    virtual void osdata(std::ostream& os) {
        if constexpr (std::is_same_v<T, std::unique_ptr<setitr>>) {
            os << "#" << name() << "=";
            if (value) {
                // Format elements via value->getitrpos(false), or delegate to a helper
            }
            os << "\n";
        } else {
            os << "#" << name() << "=" << value << "\n";
        }
    }


    // virtual void osdata(std::ostream& os) {
        // os << "#" << name() << "=" << value << "\n";
    // }
    virtual ~graphoutcome() {}
};

template<typename T>
class genericgraphoutcome: public graphoutcome<T> {
protected:
    const std::string _name;
    const std::string _longname;
public:
    genericgraphoutcome(const std::string namein, const std::string longnamein, graphitem* giin, const int newvalue)
        : graphoutcome<T>(giin,newvalue),_name{namein},_longname{longnamein} {}
    std::string name() override {return _name;}
    std::string longname() override {return _longname;}


};

class commentoutcome : public graphoutcome<std::string> {
public:
    std::string name() override {return "Comment";}
    std::string longname() override {return "User comment";}
};

class fpoutcome : public graphoutcome<LONGINT> {
public:
    const FP* fp;
    fpoutcome(const FP* infp,  graphitem* giin, const int newvalue) : graphoutcome<LONGINT>(giin,newvalue),fp{infp} {}
    std::string name() override {return "FP";}
    std::string longname() override {return "Fingerprint";}
};

class automorphismsoutcome : public graphoutcome<LONGINT> {
public:
    std::string name() override {return "automorphisms";}
    std::string longname() override {return "Number of automorphisms";}
    automorphismsoutcome(graphitem* giin, const int newvalue) : graphoutcome<LONGINT>(giin,newvalue) {}
};

class isomorphismsoutcome : public graphoutcome<LONGINT> {
public:
    const graphitem* gi2;
    std::string name() override {return "isomorphisms";}
    std::string longname() override {return "Number of automorphisms with adjacent graph";}
    isomorphismsoutcome(graphitem* gi2in, graphitem* giin, const int newvalue) : graphoutcome<LONGINT>(giin,newvalue), gi2{gi2in} {}
};

template<typename Tm>
class abstractmeasureoutcome : public graphoutcome<Tm> {
    std::string _shortname;
    std::string _name;
    public:
    abstractmeasureoutcome(abstractmeasure<Tm>* msin, graphitem* giin, Tm newmvalue)
        : graphoutcome<Tm>(giin,newmvalue),_shortname{msin->shortname()}, _name{msin->name} {}
    std::string name() override {return _shortname;}
    std::string longname() override {return _name;}
};

template<typename Tm>
class ameasoutcome : public graphoutcome<Tm> {
    std::string _shortname;
    std::string _name;
public:
    ameasoutcome(TypedAbstractMeas<Tm>* pamin, graphitem* giin, Tm newmvalue)
        : graphoutcome<Tm>(giin,newmvalue),_shortname{pamin->shortname}, _name{pamin->name} {}
    std::string name() override {return _shortname;}
    std::string longname() override {return _name;}
};

template<typename Tm>
class setoutcome : public graphoutcome<Tm> {
    std::string _shortname;
    std::string _name;
public:
    setoutcome(TypedAbstractMeas<Tm>* pamin, graphitem* giin, std::unique_ptr<setitr> newvaluein )
        : graphoutcome<Tm>(giin, std::move(newvaluein)),_shortname{pamin->shortname}, _name{pamin->name} {}
    std::string name() override {return _shortname;}
    std::string longname() override {return _name;}
};

template<typename Tm>
class tupleoutcome : public graphoutcome<Tm> {
    std::string _shortname;
    std::string _name;
public:
    tupleoutcome(TypedAbstractMeas<Tm>* pamin, graphitem* giin, std::unique_ptr<setitr> newvaluein )
        : graphoutcome<Tm>(giin, std::move(newvaluein)),_shortname{pamin->shortname}, _name{pamin->name} {}
    std::string name() override {return _shortname;}
    std::string longname() override {return _name;}
};

template<typename Tm>
class stringoutcome : public graphoutcome<Tm> {
    std::string _shortname;
    std::string _name;
public:
    stringoutcome(TypedAbstractMeas<Tm>* pamin, graphitem* giin, std::string* newvaluein )
        : graphoutcome<Tm>(giin, newvaluein),_shortname{pamin->shortname}, _name{pamin->name} {}
    std::string name() override {return _shortname;}
    std::string longname() override {return _name;}
};

template<typename Tm>
class gmeasoutcome : public graphoutcome<Tm> {
    std::string _shortname;
    std::string _name;
public:
    gmeasoutcome(TypedAbstractMeas<Tm>* pamin, graphitem* giin, neighborstype* newvaluein )
        : graphoutcome<Tm>(giin, newvaluein),_shortname{pamin->shortname}, _name{pamin->name} {}
    std::string name() override {return _shortname;}
    std::string longname() override {return _name;}
};

inline void graphitem::osmachinereadablegraph( std::ostream &os ) {
    if (!intitems.empty() || !boolitems.empty() || !doubleitems.empty() || !setitems.empty()
        || !tupleitems.empty() || name != "") {
        os << "/* #name=" << name << "\n";
        for (VERTEX_t i = 0; i < intitems.size(); ++i) {
            os << " * ";
            intitems[i]->osdata(os);
        }
        for (VERTEX_t i = 0; i < boolitems.size(); ++i) {
            os << " * ";
            boolitems[i]->osdata(os);
        }
        for (VERTEX_t i = 0; i < doubleitems.size(); ++i) {
            os << " * ";
            doubleitems[i]->osdata(os);
        }
        for (VERTEX_t i = 0; i < setitems.size(); ++i)
        {
            os << " * ";
            setitems[i]->osdata(os);
        }
        for (VERTEX_t i = 0; i < tupleitems.size(); ++i)
        {
            os << " * ";
            tupleitems[i]->osdata(os);
        }
        os << " */\n";
    }
    if (g->vertexlabels.size() != g->dim) {
        char ch = 'a';
        int idx = 1;
        for (VERTEX_t i = 0; i < g->dim; ++i) {
            if (idx == 1)
                g->vertexlabels.push_back( std::string{ ch++ });
            else
                g->vertexlabels.push_back(std::string{ch++} + std::to_string(idx));
            if (ch == 'z') {
                idx++;
                ch = 'a';
            }
        }
    }
    for (auto l : g->vertexlabels) {
        os << l << " ";
    }
    os << "END\n";
    for (VERTEX_t i = 0; i < g->dim-1; ++i) {
        bool emptyline = true;
        for (VERTEX_t j = i+1; j < g->dim; ++j) {
            if (g->am->view.get_edge(i,j)) {
                os << g->vertexlabels[i] << g->vertexlabels[j] << " ";
                emptyline = false;
            }
        }
        if (!emptyline)
            os << "\n";
    }
    os << "END\n";
}

class abstractsubobjectitem : public graphitem
{
public:
    graphitem* parentgi;

    std::string shortname;

    VERTEX_t* m = nullptr;

    std::string str; // used to pass vertex labels, edges, etc.

    std::vector<VERTEX_t> intvertices {};

    // graphtype* g;
    // neighborstype* ns;

    virtual bool ositem( std::ostream& os, std::string verbositylevel ) {
        os << classname << " " << name << ":\n";
        return true;
    }
    virtual bool isitem( std::istream& is ) {return true;}
    virtual void freemem() {}


    abstractsubobjectitem( graphitem* parentgiin, std::string shortnamein, std::string strin )
        : graphitem(), parentgi{parentgiin}, shortname{shortnamein}, str{strin}
    {
        classname = "SUBOBJECT";
        verbositylevel = VERBOSE_SUBOBJECT;
    }

    ~abstractsubobjectitem() {
        delete m;
    }

};


class inducedsubgraphitem : public abstractsubobjectitem
{
public:

    graphtype* typeg;
    neighborstype* typens;

    virtual bool ositem( std::ostream& os, std::string verbositylevel ) {
        os << classname << " " << name << ":\n";
        os << "Subgraph of parent " << parentgi->name << ":\n";
        osadjacencymatrix(os,g);
        osneighbors(os,ns);
        return true;
    }


    inducedsubgraphitem( graphitem* parentgraphin, std::string strin )
        : abstractsubobjectitem(parentgraphin, "n", strin)
    {
        auto vgs = new verticesforgraphstyle;
        auto workingv = vgs->getvertices(str); // allow unsorted and allow repeats
        getintvertices(workingv);
        induce();
        delete vgs;
    }

    void getintvertices( std::vector<std::string> strvertices )
    {
        intvertices.clear();
        for (auto s : strvertices)
        {
            bool found = false;
            for (auto i = 0; !found && (i < parentgi->g->vertexlabels.size()); ++i)
            {
                if (s==parentgi->g->vertexlabels[i])
                {
                    found = true;
                    intvertices.push_back(i);
                }
            }
        }
    }

    void induce()
    {
        if (!parentgi)
            return;
        auto pg = parentgi->g;
        //auto pns = parentgraph->ns;
        auto pdim = pg->dim;
        typeg = new graphtype(intvertices.size());
        int dim = typeg->dim;
        for (VERTEX_t i = 0; i < dim; ++i)
        {
            for (VERTEX_t j = i+1; j < dim; ++j)
            {
                bool b = pg->am->view.get_edge(intvertices[i],intvertices[j]);
                typeg->am->view.write_edge(i,j,b);
            }
        }
        typens = new neighborstype(typeg);
    }

};

class vertexsetsubobjectitem : public abstractsubobjectitem
{
public:

    vertexsetsubobjectitem( graphitem* parentgraphin, std::string strin )
        : abstractsubobjectitem(parentgraphin, "v", strin) {}

};

class edgesetsubobjectitem : public abstractsubobjectitem
{
public:

    edgesetsubobjectitem( graphitem* parentgraphin, std::string strin )
        : abstractsubobjectitem(parentgraphin, "e", strin) {}

};



template<typename T> abstractsubobjectitem* abstractsubobjectitemfactory(graphitem* parentgi, std::string strin)
{
    return new T(parentgi, strin);
}



class pairwisedisjointitem : public workitems {
public:
    size_t cnt = 0;
    size_t total = 1;

    virtual bool ositem( std::ostream& os, std::string verbositylevel ) {
        os << classname << " " << name << ":\n";
        os << cnt << " out of " << total << ": " << (double)cnt / (double)total << "\n";
        return true;
    }
    void osverbosity(std::ostream& os) override
    {
        workitems::osverbosity(os);
        os << "\t\t" << "no suboptions\n";
    }


    pairwisedisjointitem() : workitems() {
        classname = "PAIRWISEDISJOINT";
        verbositylevel = VERBOSE_PAIRWISEDISJOINT;

    }
};








#endif //GRAPHOUTCOMEITEM_H
