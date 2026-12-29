//
// Created by peter on 2026-12-29.
//

#ifndef FLAGCALC_FEATURE_LOWERP_H
#define FLAGCALC_FEATURE_LOWERP_H

#include "feature.h"

class pairwisedisjointrandomfeature : public feature {
protected:
    std::vector<pairwisedisjointrandomgraph*> rgs {};
    public:
    virtual void listoptions() override {
        feature::listoptions();
        *_os << "\t" << "<name>: \t\t\t first give the name of the graph to take subobjects from\n";
        *_os << "\t" << "t=\"vertices\": \t\t use the subgraph induced by the vertices \"type\" listed\n";
        *_os << "\t" << "fn=\"graph\": \t\t where fn is f1, f2, etc.: specify the given \"flags\"\n";
        *_os << "\t" << "r=<rgs>(<params>): \t randomly extend the subobjects up to the parameters provided\n";
        *_os << "\t\t\t\t\t where <rgs> is one of:\n";
        for (int n = 0; n < rgs.size(); ++n)
        {
            *_os << "\t\t\"" << rgs[n]->shortname() << "\": \t" << rgs[n]->name << "\n";
        }

    }


    std::string cmdlineoption() override {return "p";}
    std::string cmdlineoptionlong() override { return "pairwisedisjoint"; }
    pairwisedisjointrandomfeature( std::istream* is, std::ostream* os, workspace* ws )
        : feature( is, os, ws )
    {

        // add any new abstractrandomgraph types to the list here...

        auto rs1 = new uniformpairwisedisjointrandomgraph;
        rgs.push_back(rs1);

        // add any new abstract subobject types to the list here...

    }

    ~pairwisedisjointrandomfeature()
    {}


    std::vector<std::vector<graphtype*>> threadrandomgraphs( pairwisedisjointrandomgraph* r,
        std::vector<VERTEX_t> dims, graphtype* parentgi, std::vector<VERTEX_t>* subg, const size_t cnt) const
    {
        std::vector<std::vector<graphtype*>> res {};
        if (cnt == SIZE_MAX || cnt == 0)
            return res;

        auto g = r->randomgraphs(dims,parentgi,subg, cnt, thread_count);
        for (auto r : g)
        {
            res.push_back(r);
        }
        return res;
    }





    void execute(const std::vector<std::string>& args) override {
        std::vector<std::pair<std::string,std::string>> parsedargs = cmdlineparseiterationtwo(args);


        size_t rgsidx = SIZE_MAX; // uninitialized
        std::vector<std::string> rgparams {};
        std::vector<graphitem*> flags {};
        std::vector<std::string> workingv {};
        std::vector<VERTEX_t> subg {};

        std::string giname;
        if (parsedargs.size() > 0)
            if (parsedargs[0].first == "default" || parsedargs[0].first == "g")
                giname = parsedargs[0].second;
            else
            {
                std::cout << "Error: use -p along with a graph name\n";
                return;
            }
        else
        {
            std::cout << "Error: use -p along with a graph name\n";
            return;
        }

        bool found = false;
        size_t i;
        for (i = 0; !found && (i < _ws->items.size()); ++i)
        {
            found = found || _ws->items[i]->name == giname;

        }
        graphitem* gi;
        if (found)
        {
            if (gi = dynamic_cast<graphitem*>(_ws->items[--i]))
            {
                for (size_t j = 1; j < parsedargs.size(); ++j)
                {
                    found = false;

                    if (parsedargs[j].first == "t") {
                        auto vgs = new verticesforgraphstyle;
                        workingv = vgs->getvertices(parsedargs[j].second); // allow unsorted and allow repeats


                        // "getintvertices"
                        subg.clear();
                        for (auto s : workingv)
                        {
                            bool found = false;
                            for (size_t i = 0; !found && (i < gi->g->vertexlabels.size()); ++i)
                            {
                                if (s==gi->g->vertexlabels[i])
                                {
                                    found = true;
                                    subg.push_back(i);
                                }
                            }
                        }


                        delete vgs;
                    }


                    if (parsedargs[j].first.size() > 1 && parsedargs[j].first[0] == 'f' && is_number(parsedargs[j].first.substr(1, parsedargs[j].first.size()-1))) {
                        int fn = stoi(parsedargs[j].first.substr(1, parsedargs[j].first.size()-1));
                        auto gi = new graphitem();
                        gi->g = igraphstyle({parsedargs[j].second});
                        gi->ns = new neighbors(gi->g);
                        gi->name = _ws->getuniquename(gi->classname);
                        _ws->items.push_back(gi);
                        flags.resize(fn < flags.size() ? flags.size() : fn);
                        flags[fn-1] = gi;
                        continue;
                    }

                    if (parsedargs[j].first == "r")
                    {
                        auto parsedargs2 = cmdlineparseiterationthree(parsedargs[j].second);

                        for (size_t r = 0; r < parsedargs2.size(); ++r)
                        {
                            for (size_t l = 0; l < rgs.size(); ++l)
                            {
                                if (parsedargs2[r].first == rgs[l]->shortname())
                                {
                                    rgsidx = l;
                                    rgparams = parsedargs2[r].second;
                                    //for (int k = 0; k < rgparams.size(); ++k)
                                    //    std::cout << "rgparam " << rgparams[k] << ", ";
                                    //std::cout << "\n";
                                }
                            }
                        }
                    }
                }
                //
            } else
                std::cout << "Error dynamically casting to graphitem*\n";
        } else
        {
            std::cout << "Unknown graph item named " << giname << "\n";
            return;
        }
        if (rgsidx != SIZE_MAX)
        {
            std::vector<std::vector<graphtype*>> pdrg {};
            std::vector<std::vector<neighborstype*>> pdrns {};
            std::vector<VERTEX_t> dims;
            dims.resize(flags.size());
            for (VERTEX_t i = 0; i < flags.size(); ++i) {
                dims[i] = flags[i]->g->dim;
            }

            size_t outof = 0;
            if (rgparams.size() > 0)
                outof = stoi(rgparams[0]);

            // unsigned const thread_count = std::thread::hardware_concurrency();
            // unsigned const thread_count = 1;

            VERTEX_t cnt2 = 0;
            const double section = static_cast<double>(outof) / static_cast<double>(thread_count);
            std::vector<std::future<std::vector<std::vector<graphtype*>>>> t;
            t.resize(thread_count);
            for (size_t m = 0; m < thread_count; ++m) {
                const auto startidx = static_cast<size_t>(m * section);
                const auto stopidx = static_cast<size_t>((m + 1.0) * section);

                t[m] = std::async(&pairwisedisjointrandomfeature::threadrandomgraphs,this,
                    rgs[rgsidx], dims, gi->g, &subg, stopidx-startidx);

            }
            for (int m = 0; m < thread_count; ++m)
            {
                auto w = t[m].get();
                for (auto r : w)
                {
                    pdrg.push_back(r);
                }
            }

            int cnt = 0;
            std::vector<VERTEX_t*> m1s;
            std::vector<VERTEX_t*> m2s;
            m1s.resize(flags.size());
            for (VERTEX_t j = 0; j < flags.size(); ++j) {
                int dim = flags[j]->g->dim;
                m1s[j] = (VERTEX_t*)malloc(dim*sizeof(VERTEX_t));
                memset(m1s[j],0,dim*sizeof(VERTEX_t));
                for (VERTEX_t i = 0; i < subg.size(); ++i) {
                    for (int k = 0; k < dim; ++k) {
                        if (subg[i] == k)
                            m1s[j][k] = subg[i] + 1;
                    }
                }
            }
            m2s.resize(flags.size());
            for (VERTEX_t j = 0; j < flags.size(); ++j) {
                int dim = flags[j]->g->dim;
                m2s[j] = (VERTEX_t*)malloc(dim*sizeof(VERTEX_t));
                memset(m2s[j],0,dim*sizeof(VERTEX_t));
                for (VERTEX_t i = 0; i < subg.size(); ++i) {
                    for (int k = 0; k < dim; ++k) {
                        if (subg[i] == k)
                            m2s[j][k] = subg[i] + 1;
                    }
                }
            }
            pdrns.resize(pdrg.size());
            for (VERTEX_t i = 0; i < pdrg.size(); ++i) {
                pdrns[i].resize(pdrg[i].size());
                for (int k = 0; k < pdrg[i].size(); ++k) {
                    pdrns[i][k] = new neighborstype(pdrg[i][k]);
                }
                bool match = true;
                for (VERTEX_t j = 0; match && (j < flags.size()); ++j) {
                    match = match && existsiso2(m1s[j],m2s[j],flags[j]->g,flags[j]->ns,pdrg[i][j],pdrns[i][j]);
                }
                cnt += match ? 1 : 0;
            }

            auto wi = new pairwisedisjointitem();
            wi->cnt = cnt;
            wi->total = pdrg.size();
            _ws->items.push_back(wi);


            for (auto p : pdrg)
                for (auto g : p)
                    delete g;
            for (auto n : pdrns )
                for (auto ns : n)
                    delete ns;
            pdrg.clear();
            pdrns.clear();
        }
    }


};



#endif //FLAGCALC_FEATURE_P_H
