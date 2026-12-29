//
// Created by peter on 2026-12-29.
//

#ifndef FLAGCALC_FEATURE_UPPERR_H
#define FLAGCALC_FEATURE_UPPERR_H
#include <string>

#include "feature.h"


class samplegraphsfeature : public feature {
public:
    double percent = -1;
    std::string cmdlineoption() {
        return "R";
    }
    std::string cmdlineoptionlong() {
        return "samplegraphsforpairwiseequiv";
    }
    void listoptions() override {
        feature::listoptions();

        *_os << "\t" << "all: \t\t\t\t sample the graphs on the workspace pairwise for isomorphism\n";
        *_os << "\t" << "sub: \t\t\t\t sample the subgraphs on the workspace pairwise for isomporphism\n";
        *_os << "\t" << "cnt=<n>: \t\t\t sample the last n graphs on the workspace pairwise for isomporphism\n";
        *_os << "\t" << "c=<outof>: \t\t\t how many samples to take\n";
    }

    samplegraphsfeature( std::istream* is, std::ostream* os, workspace* ws ) : feature( is, os, ws) {}

    enum class SampleGraphsMode {
        Small,
        SmSub,
        SmCnt
    };
    size_t sampleobjectsrandom( std::vector<WORKSPACEINDEX_t>* items, SampleGraphsMode sm, const WORKSPACEINDEX_t cnt)
    {
        size_t res = 0;
        size_t sz = items->size();

        std::random_device dev;
        std::mt19937 rng(dev());
        std::uniform_int_distribution<std::mt19937::result_type> dist10000(0,RANDOMRANGE-1);

        if (sm == SampleGraphsMode::SmSub)
        {
            for (VERTEX_t j = 0; j < cnt; ++j)
            {
                auto i1 = static_cast<size_t>(static_cast<double>(dist10000(rng)) * static_cast<double>(sz) / (RANDOMRANGEdouble));
                auto i2 = static_cast<size_t>(static_cast<double>(dist10000(rng)) * static_cast<double>(sz) / (RANDOMRANGEdouble));

                auto w1 = _ws->items[(*items)[i1]];
                auto w2 = _ws->items[(*items)[i2]];
                if (const auto a1 = dynamic_cast<abstractsubobjectitem*>(w1))
                    if (const auto a2 = dynamic_cast<abstractsubobjectitem*>(w2)) {
                        if (a1->intvertices.size() == a2->intvertices.size()) {
                            if (!a1->m) {
                                VERTEX_t dim = a1->g->dim;
                                a1->m = static_cast<VERTEX_t*>(malloc(dim * sizeof(VERTEX_t)));
                                memset(a1->m,0,dim*sizeof(VERTEX_t));
                                for (VERTEX_t i = 0; i < a1->intvertices.size(); ++i) {
                                    for (VERTEX_t j = 0; j < dim; ++j) {
                                        if (a1->intvertices[i] == j)
                                            a1->m[j] = a2->intvertices[i] + 1;
                                    }
                                }
                            }
                            if (!a2->m) {
                                VERTEX_t dim = a2->g->dim;
                                a2->m = (VERTEX_t*)malloc(dim*sizeof(VERTEX_t));
                                memset(a2->m,0,dim*sizeof(VERTEX_t));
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
                                res++;

                        }
                    }
            }
        }
        if (sm == SampleGraphsMode::Small || sm == SampleGraphsMode::SmCnt)
        {
            for (VERTEX_t j = 0; j < cnt; ++j)
            {

                auto i1 = static_cast<size_t>(static_cast<double>(dist10000(rng)) * static_cast<double>(sz) / (RANDOMRANGEdouble));
                auto i2 = static_cast<size_t>(static_cast<double>(dist10000(rng)) * static_cast<double>(sz) / (RANDOMRANGEdouble));

                auto w1 = _ws->items[(*items)[i1]];
                auto w2 = _ws->items[(*items)[i2]];
                if (const auto a1 = dynamic_cast<graphitem*>(w1))
                    if (const auto a2 = dynamic_cast<graphitem*>(w2))
                    {
                        if (existsiso2( nullptr, nullptr, a1->g, a1->ns, a2->g, a2->ns ))
                            res++;
                    } else
                    {
                        std::cerr << "Dynamic cast error \n";
                    }
                else
                {
                    std::cerr << "Dynamic cast error \n";
                }
            }
        }
        return res;
    };


    void execute(const std::vector<std::string>& args) override {

        SampleGraphsMode sm = SampleGraphsMode::Small;
        WORKSPACEINDEX_t cnt = EMPTY_WORKSPACEINDEX;
        WORKSPACEINDEX_t outof = 0;

        std::vector<std::pair<std::string,std::string>> parsedargs = cmdlineparseiterationtwo(args);
        for (VERTEX_t i = 0; i < parsedargs.size(); ++i)
        {
            if (parsedargs[i].first == "all" || (parsedargs[i].first == "default" && parsedargs[i].second == "all")) {
                sm = SampleGraphsMode::Small;
                continue;
            }
            if (parsedargs[i].first == "sub" || (parsedargs[i].first == "default" && parsedargs[i].second == "sub")) {
                sm = SampleGraphsMode::SmSub;
                continue;
            }

            if (parsedargs[i].first == "cnt" && is_number(parsedargs[i].second)) {
                sm = SampleGraphsMode::SmCnt;
                cnt = stoi(parsedargs[i].second);
                continue;
            }

            if (is_number(parsedargs[i].first))
            {
                outof = stoi(parsedargs[i].first);
                continue;
            }

            if (parsedargs[i].first == "c" && is_number(parsedargs[i].second))
            {
                outof = stoi(parsedargs[i].second);
                continue;
            }
        }

        std::vector<WORKSPACEINDEX_t> items {};
        if (sm == SampleGraphsMode::Small)
        {
            for (WORKSPACEINDEX_t i = 0; i < _ws->items.size(); ++i)
            {
                if (_ws->items[i]->classname == "GRAPH")
                    if (const auto gi = dynamic_cast<graphitem*>(_ws->items[i]))
                        items.push_back(i); // default to working with all graphitems
            }
        }
        if (sm == SampleGraphsMode::SmSub) {
            for (WORKSPACEINDEX_t i = 0; i < _ws->items.size(); ++i)
            {
                if (_ws->items[i]->classname == "SUBOBJECT")
                    if (const auto asoi = dynamic_cast<abstractsubobjectitem*>(_ws->items[i]))
                        items.push_back(i); // default to working with all graphitems
            }
        }
        if (sm == SampleGraphsMode::SmCnt)
        {
            WORKSPACEINDEX_t j = _ws->items.size();
            WORKSPACEINDEX_t i = j > 0 ? j-1 : EMPTY_WORKSPACEINDEX;
            WORKSPACEINDEX_t c = 0;
            while (c < cnt && i != EMPTY_WORKSPACEINDEX) {
                if (_ws->items[i]->classname == "GRAPH")
                {
                    if (const auto gi = dynamic_cast<graphitem*>(_ws->items[i]))
                        items.push_back(i); // default to working with all graphitems
                    ++c;
                }
                i = i > 0 ? i-1 : EMPTY_WORKSPACEINDEX;
            }
        }

        if (outof == 0)
            outof = items.size();

        // unsigned const thread_count = std::thread::hardware_concurrency();
        //unsigned const thread_count = 1;

        WORKSPACEINDEX_t cnt2 = 0;
        const double section = static_cast<double>(outof) / static_cast<double>(thread_count);
        std::vector<std::future<WORKSPACEINDEX_t>> t;
        t.resize(thread_count);
        for (THREADINDEX_t m = 0; m < thread_count; ++m) {
            const auto startidx = static_cast<WORKSPACEINDEX_t>(m * section);
            const auto stopidx = static_cast<WORKSPACEINDEX_t>((m + 1.0) * section);
            t[m] = std::async(&samplegraphsfeature::sampleobjectsrandom,this,&items,sm,stopidx-startidx);
        }
        for (THREADINDEX_t m = 0; m < thread_count; ++m)
        {
            auto i = t[m].get();
            cnt2 = cnt2 + i;
        }
        // int cnt = samplematchingrandomgraphs(rgs[rgsidx],dim,edgecnt, outof);
            // --- yet a third functionality: randomly range over connected graphs (however, the algorithm should be checked for the right sense of "randomness"
            // note the simple check of starting with a vertex, recursively obtaining sets of neighbors, then checking that all
            // vertices are obtained, is rather efficient too.
            // Note also this definition of "randomness" is not correct: for instance, on a graph on three vertices, it doesn't run all the way
            //  up to and including three edges; it stops as soon as the graph is connected, i.e. at two vertices.
        auto wi = new samplematchinggraphsitem;
        wi->cnt = cnt2;
        wi->outof = outof;
        wi->name = _ws->getuniquename(wi->classname);

        wi-> percent = static_cast<double>(wi->cnt) / static_cast<double>(wi->outof);
        _ws->items.push_back(wi);

    }

};





#endif //FLAGCALC_FEATURE_R_H