//
// Created by peter on 2026-12-29.
//

#ifndef FLAGCALC_FEATURE_UPPERC_H
#define FLAGCALC_FEATURE_UPPERC_H

#include "feature.h"

class comparegraphsfeature : public feature {
public:
    double percent = -1;
    std::string cmdlineoption() {
        return "C";
    }
    std::string cmdlineoptionlong() {
        return "comparepairwiseequiv";
    }
    void listoptions() override {
        feature::listoptions();
        *_os << "\t" << "\""<<CMDLINE_ALL<< "\": \t\t\t\t compare all graphs on the workspace pairwise for isomorphism\n";
        *_os << "\t" << "\""<<CMDLINE_PASSED<< "\": \t\t\t\t compare all passed graphs on the workspace pairwise for isomorphism\n";
    }

    comparegraphsfeature( std::istream* is, std::ostream* os, workspace* ws ) : feature( is, os, ws) {}

    enum comparegraphsmodes {cmpall, cmppassed, cmpsub, cmpcnt };


    void compareobjects( std::vector<std::pair<graphitem*,int>>* items, const comparegraphsmodes mode, const int startidx, const int stopidx,
        std::vector<std::pair<int,int>>* matchinggraphs )
    {
        int sz = items->size();

        /*
        if (mode == cmpsub)
        {
            for (VERTEX_t i1 = startidx; i1 < stopidx; ++i1)
                for (VERTEX_t i2 = i1+1; i2 < sz; ++i2)
                {
                    auto w1 = _ws->items[(*items)[i1]];
                    auto w2 = _ws->items[(*items)[i2]];
                    if (abstractsubobjectitem* a1 = dynamic_cast<abstractsubobjectitem*>(w1))
                        if (abstractsubobjectitem* a2 = dynamic_cast<abstractsubobjectitem*>(w2)) {
                            if (a1->intvertices.size() == a2->intvertices.size()) {
                                if (!a1->m) {
                                    int dim = a1->g->dim;
                                    a1->m = (int*)malloc(dim*sizeof(int));
                                    memset(a1->m,0,dim*sizeof(int));
                                    for (VERTEX_t i = 0; i < a1->intvertices.size(); ++i) {
                                        for (VERTEX_t j = 0; j < dim; ++j) {
                                            if (a1->intvertices[i] == j)
                                                a1->m[j] = a2->intvertices[i] + 1;
                                        }
                                    }
                                }
                                if (!a2->m) {
                                    int dim = a2->g->dim;
                                    a2->m = (int*)malloc(dim*sizeof(int));
                                    memset(a2->m,0,dim*sizeof(int));
                                    for (VERTEX_t i = 0; i < a2->intvertices.size(); ++i) {
                                        for (VERTEX_t j = 0; j < dim; ++j) {
                                            if (a2->intvertices[i] == j)
                                                a2->m[j] = a1->intvertices[i] + 1;
                                        }
                                    }
                                }
                                // if (a1->intvertices.size() == a2->intvertices.size()) {
                                // for (VERTEX_t i = 0; i < a1->intvertices.size(); ++i)
                                // m.push_back( {a1->intvertices[i],a2->intvertices[i]});
                                if (existsiso2( a1->m, a2->m, a1->g, a1->ns, a2->g, a2->ns ))
                                    matchinggraphs->push_back(std::pair<int,int>{i1,i2});

                            }
                        }
                }
            }
            */
        if (mode == cmpall || mode == cmpcnt || mode == cmppassed)
        {
            for (VERTEX_t i1 = startidx; i1 < stopidx; ++i1)
            {
                auto a1 = (*items)[i1].first;
                for (VERTEX_t i2 = i1+1; i2 < sz; ++i2)
                {
                    auto a2 = (*items)[i2].first;
                    // the below can be replaced at small time cost with existsiso3
                    if (existsiso2( nullptr, nullptr, a1->g, a1->ns, a2->g, a2->ns ))
                        matchinggraphs->push_back(std::pair<int,int>{i1,i2});
                }
            }


        }
    }


    void execute(const std::vector<std::string>& args) override {

        comparegraphsmodes mode = cmpall;
        int cnt = 1;

        std::vector<std::pair<std::string,std::string>> parsedargs = cmdlineparseiterationtwo(args);
        for (VERTEX_t i = 0; i < parsedargs.size(); ++i)
        {
            if (parsedargs[i].first == CMDLINE_ALL || (parsedargs[i].first == "default" && parsedargs[i].second == CMDLINE_ALL)) {
                mode = cmpall;
                continue;
            }
            if (parsedargs[i].first == CMDLINE_PASSED || (parsedargs[i].first == "default" && parsedargs[i].second == CMDLINE_PASSED)) {
                mode = cmppassed;
                continue;
            }
            if (parsedargs[i].first == "sub" || (parsedargs[i].first == "default" && parsedargs[i].second == "sub")) {
                mode = cmpsub;
                continue;
            }

        }

        std::vector<std::pair<graphitem*,int>> items {};
        if (mode == cmpall)
        {
            for (VERTEX_t i = 0; i < _ws->items.size(); ++i)
            {
                if (_ws->items[i]->classname == "GRAPH")
                    if (graphitem* gi = dynamic_cast<graphitem*>(_ws->items[i]))
                        items.push_back({gi,i}); // default to working with all graphitems
            }
        }
        if (mode == cmpsub) {
            for (VERTEX_t i = 0; i < _ws->items.size(); ++i)
            {
                if (_ws->items[i]->classname == "SUBOBJECT")
                    if (abstractsubobjectitem* asoi = dynamic_cast<abstractsubobjectitem*>(_ws->items[i]))
                        items.push_back({asoi,i}); // default to working with all graphitems
            }
        }
        if (mode == cmpcnt)
        {
            int j = _ws->items.size();
            int i = j-1;
            int c = 0;
            while (c < cnt && i >= 0) {
                if (_ws->items[i]->classname == "GRAPH")
                {
                    if (graphitem* gi = dynamic_cast<graphitem*>(_ws->items[i]))
                        items.push_back({gi,i}); // default to working with all graphitems
                    ++c;
                }
                --i;
            }
        }
        if (mode == cmppassed)
        {
            int j = _ws->items.size();
            int i = 0;
            while (i < j) {
                if (_ws->items[i]->classname == "GRAPH")
                {
                    if (graphitem* gi = dynamic_cast<graphitem*>(_ws->items[i]))
                        if (gi->boolitems.size() > 0 && gi->boolitems[gi->boolitems.size()-1]->value)
                            items.push_back({gi,i}); // default to working with passed graphitems
                }
                ++i;
            }
        }

        // unsigned const thread_count = std::thread::hardware_concurrency();
        //unsigned const thread_count = 1;

        int cnt2 = 0;
        std::vector<std::vector<std::pair<int,int>>> matchinggraphss;
        matchinggraphss.resize(thread_count);
        const double section = double(items.size()) / double(thread_count);
        std::vector<std::future<void>> t;
        t.resize(thread_count);
        for (int m = 0; m < thread_count; ++m) {
            const int startidx = int(m*section);
            const int stopidx = int((m+1.0)*section);
            matchinggraphss[m].clear();

            t[m] = std::async(&comparegraphsfeature::compareobjects,this,&items,mode,startidx,stopidx,&(matchinggraphss[m]));
        }
        for (int m = 0; m < thread_count; ++m)
        {
            t[m].get();
        }



        // int cnt = samplematchingrandomgraphs(rgs[rgsidx],dim,edgecnt, outof);
            // --- yet a third functionality: randomly range over connected graphs (however, the algorithm should be checked for the right sense of "randomness"
            // note the simple check of starting with a vertex, recursively obtaining sets of neighbors, then checking that all
            // vertices are obtained, is rather efficient too.
            // Note also this definition of "randomness" is not correct: for instance, on a graph on three vertices, it doesn't run all the way
            //  up to and including three edges; it stops as soon as the graph is connected, i.e. at two vertices.




        auto wi = new comparegraphsitem;
        wi->matchinggraphs.clear();
        for (VERTEX_t i = 0; i < thread_count; ++i)
        {
            for (VERTEX_t j = 0; j < matchinggraphss[i].size(); ++j)
            {
                auto first = matchinggraphss[i][j].first;
                auto second = matchinggraphss[i][j].second;
                wi->matchinggraphs.push_back({first,second});
            }
        }
        wi->gnames.resize(items.size());
        for (VERTEX_t i = 0; i < items.size(); ++i)
            wi->gnames[i] = _ws->items[items[i].second]->name;

        wi->name = _ws->getuniquename(wi->classname);
        _ws->items.push_back(wi);

    }

};







#endif //FLAGCALC_FEATURE_C_H
