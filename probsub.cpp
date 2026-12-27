//
// Created by peterglenn on 7/22/24.
//

#include "probsub.h"
#include <future>
#include <iostream>
#include <random>
#include <iostream>
#include <string>
#include <cstring>

#include "asymp.h"
#include "types/graphs.h"


class pairwisedisjointrandomgraph {
public:
    virtual std::string shortname() {return "_arg";};
    std::string name;

    // virtual void randomgraph( graphtype* gptr, graphtype* parentg, std::vector<int>* subg ) {}
    virtual std::vector<std::vector<graphtype*>> randomgraphs( std::vector<VERTEX_t> dims, graphtype* parentg, std::vector<VERTEX_t>* subg, const size_t cnt, const unsigned thread_count ) { return {};}
    pairwisedisjointrandomgraph(const std::string namein) : name{namein} {}
};

class uniformpairwisedisjointrandomgraph : public pairwisedisjointrandomgraph {
public:
    std::string shortname() override {return "rpd1";}

    virtual void randomgraph( graphtype* gptr, graphtype* parentg, std::vector<VERTEX_t>* subg, bool* availv ) {

        int dim = gptr->dim;
        int pdim = parentg->dim;
        zerograph(gptr);
        // bool* subgadjacencymatrix = (bool*)malloc(pdim*pdim*sizeof(bool));
        // memset( subgadjacencymatrix,0,pdim*pdim*sizeof(bool));
        bool* subgbool = (bool*)malloc(pdim*sizeof(bool));
        memset( subgbool,0,pdim*sizeof(bool));
        // for (auto a  : *subg)
            // for (auto b : *subg)
            // {
                // subgadjacencymatrix[a*pdim + b] = true;
            // }
        for (VERTEX_t i = 0; i < subg->size(); ++i)
            subgbool[(*subg)[i]] = true;

        std::random_device dev;
        std::mt19937 rng(dev());
        std::uniform_int_distribution<std::mt19937::result_type> dist10000(0,RANDOMRANGE-1);

        int d = subg->size();
        if (pdim <= subg->size())
        {
            // delete subgadjacencymatrix;
            delete subgbool;
            return;
        }
        int rvertex = -1;
        while (d < dim)
        {
            while (rvertex < 0 || (rvertex >= 0 && (subgbool[rvertex] || !availv[rvertex])))
                rvertex = (int)((dist10000(rng) * (double)(pdim))/RANDOMRANGE);
            subgbool[rvertex] = true;
            availv[rvertex] = false;
            ++d;
        }
        int r = 0;
        int s;
        int i = 0;
        while (i < pdim)
        {
            while (i < pdim && !subgbool[i])
                ++i;
            if (i >= pdim)
                break;
            int j = i+1;
            s = r+1;
            while (j < pdim)
            {
                while (j < pdim && !subgbool[j])
                    ++j;
                if (j >= pdim)
                    break;
                bool b = parentg->am->view.get_edge(i,j);
                gptr->am->view.write_edge(r,s,b);
                ++s;
                ++j;
            }
            ++r;
            ++i;
        }
        // delete subgadjacencymatrix;
        delete subgbool;
    }


    std::vector<std::vector<graphtype*>> subrandomgraphsinternal(std::vector<VERTEX_t> dims, graphtype* parentg, std::vector<VERTEX_t>* subg, const size_t cnt) {
        std::vector<std::vector<graphtype*>> res {};

        res.resize(cnt);
        for (VERTEX_t i = 0; i < cnt; ++i) {
            bool* availv = (bool*)malloc(parentg->dim * sizeof(bool));
            for (VERTEX_t j = 0; j < parentg->dim; ++j)
                availv[j] = true;
            for (VERTEX_t j = 0; j < dims.size(); ++j) {
                graphtype* rg = new graphtype(dims[j]);
                randomgraph(rg,parentg,subg,availv);;
                res[i].push_back(rg);
            }
            delete availv;
        }
        return res;
    }


    std::vector<std::vector<graphtype*>> randomgraphs( std::vector<VERTEX_t> dims, graphtype* parentg, std::vector<VERTEX_t>* subg, const size_t cnt, const unsigned thread_count ) override {

        // unsigned const thread_count = std::thread::hardware_concurrency();
        //unsigned const thread_count = 1;

        double section = static_cast<double>(cnt)/static_cast<double>(thread_count);
        // Note: MUST play safe in the abstractrandomgraph class so it won't contend

        std::vector<std::future<std::vector<std::vector<graphtype*>>>> t {};
        t.resize(thread_count);
        for (VERTEX_t j = 0; j < thread_count; ++j) {
            const auto startidx = static_cast<size_t>(j * section);
            const auto stopidx = static_cast<size_t>((j + 1.0) * section);
            t[j] = std::async(&uniformpairwisedisjointrandomgraph::subrandomgraphsinternal,this,dims,parentg,subg,stopidx-startidx);
        }
        std::vector<std::vector<std::vector<graphtype*>>> gvv {};
        gvv.resize(thread_count);
        for (VERTEX_t j = 0; j < thread_count; ++j) {
            gvv[j] = t[j].get();
        }
        std::vector<std::vector<graphtype*>> res {};
        res.resize(cnt);
        //std::cout << (thread_count-1)*section + int(section) << "<-- highest index\n";
        for (VERTEX_t j = 0; j < thread_count; ++j) {
            //std::cout<<"section " << section << " , j*section  ="<< j*section << "\n";
            for (VERTEX_t i = 0; i < gvv[j].size(); ++i) {
                res[int(j*section + i)] = gvv[j][i];
                //res.push_back(gvv[j][i]);
            }
        }
        return res;
    }

    uniformpairwisedisjointrandomgraph() : pairwisedisjointrandomgraph("uniform pairwise disjoint random") {}

};



class abstractsubrandomgraph {
public:
    virtual std::string shortname() {return "_arg";};
    std::string name;

    virtual void randomgraph( graphtype* gptr, graphtype* parentg, std::vector<VERTEX_t>* subg ) {}
    virtual std::vector<graphtype*> randomgraphs( const VERTEX_t dim, graphtype* parentg, std::vector<VERTEX_t>* subg, const size_t cnt ) { return {};}
    abstractsubrandomgraph(const std::string namein) : name{namein} {}
};

class abstractparameterizedsubrandomgraph : public abstractsubrandomgraph {
public:
    std::vector<std::string> ps;
    virtual void setparams( std::vector<std::string> psin ) {
        ps = psin;
    }
    abstractparameterizedsubrandomgraph(const std::string namein) : abstractsubrandomgraph(namein) {}
};

class legacyabstractsubrandomgraph : public abstractsubrandomgraph {
public:
    std::vector<graphtype*> subrandomgraphsinternal(const VERTEX_t dim, graphtype* parentg, std::vector<VERTEX_t>* subg, const size_t cnt) {
        std::vector<graphtype*> res {};
        res.resize(cnt);
        for (size_t i = 0; i < cnt; ++i) {
            graphtype* rg = new graphtype(dim);
            randomgraph(rg,parentg,subg);;
            res[i] = rg;
        }
        return res;
    }


    virtual void randomgraph( graphtype* gptr, graphtype* parentg, std::vector<VERTEX_t>* subg ) {};
    /* The rules for the above virtual function: it must not modify the object's variables
     * lest it create a contention when threaded. Use local variables instead,
     * e.g. such as _edgecnt; just use the local version of it. */

    std::vector<graphtype*> randomgraphs( const VERTEX_t dim, graphtype* parentg, std::vector<VERTEX_t>* subg, const size_t cnt, const unsigned thread_count ) {
        // unsigned const thread_count = std::thread::hardware_concurrency();
        //unsigned const thread_count = 1;

        double section = double(cnt)/double(thread_count);
        // Note: MUST play safe in the abstractrandomgraph class so it won't contend

        std::vector<std::future<std::vector<graphtype*>>> t {};
        t.resize(thread_count);
        for (size_t j = 0; j < thread_count; ++j) {
            const auto startidx = static_cast<size_t>(j * section);
            const auto stopidx = static_cast<size_t>((j + 1.0) * section);
            t[j] = std::async(&legacyabstractsubrandomgraph::subrandomgraphsinternal,this,dim,parentg,subg,stopidx-startidx);
        }
        std::vector<std::vector<graphtype*>> gvv {};
        gvv.resize(thread_count);
        for (size_t j = 0; j < thread_count; ++j) {
            gvv[j] = t[j].get();
        }
        std::vector<graphtype*> res {};
        res.resize(cnt);
        //std::cout << (thread_count-1)*section + int(section) << "<-- highest index\n";
        for (size_t j = 0; j < thread_count; ++j) {
            //std::cout<<"section " << section << " , j*section  ="<< j*section << "\n";
            for (VERTEX_t i = 0; i < gvv[j].size(); ++i) {
                res[j*section + i] = gvv[j][i];
                //res.push_back(gvv[j][i]);
            }
        }
        return res;
    }

    legacyabstractsubrandomgraph(std::string namein) : abstractsubrandomgraph(namein) {}
};

class legacystdrandomsubgraph : public legacyabstractsubrandomgraph {
    double _edgecnt;
public:
    std::string shortname() {return "rs1";};
    legacystdrandomsubgraph() : legacyabstractsubrandomgraph("random graph of dim=p[0], and p[1] is how many") {}
    virtual void randomgraph( graphtype* gptr, graphtype* parentg, std::vector<VERTEX_t>* subg ) override {
        legacyabstractsubrandomgraph::randomgraph(gptr, parentg, subg);
        //name = "random graph with edgecnt probability " + std::to_string(_edgecnt);
        //_edgecnt = edgecnt;

        VERTEX_t dim = gptr->dim;
        VERTEX_t pdim = parentg->dim;
        zerograph(gptr);
        // bool* subgadjacencymatrix = (bool*)malloc(pdim*pdim*sizeof(bool));
        // memset( subgadjacencymatrix,0,pdim*pdim*sizeof(bool));
        bool* subgbool = (bool*)malloc(pdim*sizeof(bool));
        memset( subgbool,0,pdim*sizeof(bool));
        // for (auto a  : *subg)
            // for (auto b : *subg)
            // {
                // subgadjacencymatrix[a*pdim + b] = true;
            // }

        for (VERTEX_t i = 0; i < subg->size(); ++i)
            subgbool[(*subg)[i]] = true;

        std::random_device dev;
        std::mt19937 rng(dev());
        std::uniform_int_distribution<std::mt19937::result_type> dist10000(0,RANDOMRANGE-1);

        VERTEX_t d = subg->size();
        if (pdim <= subg->size())
        {
            // delete subgadjacencymatrix;
            delete subgbool;
            return;
        }
        VERTEX_t rvertex = EMPTY_VERTEX;
        while (d < dim)
        {
            while (rvertex == EMPTY_VERTEX || (rvertex != EMPTY_VERTEX && subgbool[rvertex]))
                rvertex = static_cast<VERTEX_t>((dist10000(rng) * static_cast<double>(pdim)) / RANDOMRANGE);
            subgbool[rvertex] = true;
            ++d;
        }
        VERTEX_t r = 0;
        VERTEX_t s;
        VERTEX_t i = 0;
        while (i < pdim)
        {
            while (i < pdim && !subgbool[i])
                ++i;
            if (i >= pdim)
                break;
            VERTEX_t j = i+1;
            s = r+1;
            while (j < pdim)
            {
                while (j < pdim && !subgbool[j])
                    ++j;
                if (j >= pdim)
                    break;
                gptr->am->view.write_edge(r,s,parentg->am->view.get_edge(i,j));
                ++s;
                ++j;
            }
            ++r;
            ++i;
        }
        // delete subgadjacencymatrix;
        delete subgbool;
    }
};


template<typename T>
class legacyrandomsubgraph : public abstractparameterizedsubrandomgraph {
protected:
    T* legacyrandomsubgraphptr {};
public:
    unsigned thread_count = std::thread::hardware_concurrency();
    std::string shortname() {return legacyrandomsubgraphptr->shortname();}

    void randomgraph(graphtype* gptr,graphtype* parentg, std::vector<VERTEX_t>* subg ) override {
        legacyrandomsubgraphptr->randomgraph(gptr,parentg, subg);
    }
    std::vector<graphtype*> randomgraphs(const VERTEX_t dim,graphtype* parentg, std::vector<VERTEX_t>* subg, const size_t cnt ) override {
        // if (ps.size()>0)
            // dim = stoi(ps[0]);
        // if (ps.size()>1)
            // edgecnt = stof(ps[1]);
        return legacyrandomsubgraphptr->randomgraphs(dim,parentg,subg,cnt,thread_count);
    }

    legacyrandomsubgraph() : legacyrandomsubgraphptr{new T}, abstractparameterizedsubrandomgraph("legacy random graph") {
        name = legacyrandomsubgraphptr->name;
    }
    ~legacyrandomsubgraph() {
        delete legacyrandomsubgraphptr;
    }
};
