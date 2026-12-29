//
// Created by peter on 2026-12-29.
//

#ifndef FLAGCALC_FEATURE_LR_H
#define FLAGCALC_FEATURE_LR_H
#include "feature.h"


class abstractrandomgraphsfeature : public feature {
protected:
    std::vector<abstractparameterizedrandomgraph*> rgs {};

public:
    virtual void listoptions() override {
        feature::listoptions();
    }
    abstractrandomgraphsfeature( std::istream* is, std::ostream* os, workspace* ws ) : feature( is, os, ws) {

        // add any new abstractrandomgraph types to the list here...

        auto rg1 = new legacyrandomgraph<legacystdrandomgraph>();
        auto rg2 = new legacyrandomgraph<legacyrandomgraphonnedges>();
        auto rg3 = new legacyrandomgraph<legacyrandomconnectedgraph>();
        auto rg4 = new legacyrandomgraph<legacyrandomconnectedgraphfixededgecnt>();
        auto rg5 = new legacyrandomgraph<legacyweightedrandomconnectedgraph>();
        auto rreg = new legacyrandomgraph<randomregulargraph>();

        rgs.push_back(rg1);
        rgs.push_back(rg2);
        rgs.push_back(rg3);
        rgs.push_back(rg4);
        rgs.push_back(rg5);
        rgs.push_back(rreg);
    }

    ~abstractrandomgraphsfeature() {

        for (VERTEX_t i = 0; i < rgs.size();++i) {
            delete rgs[i];
        }
    }

};


class legacysamplerandomgraphsfeature : public abstractrandomgraphsfeature {
public:
    double percent = -1;
    std::string cmdlineoption() {
        return "L";
    }
    std::string cmdlineoptionlong() {
        return "legacysamplerandomgraphsforpairwiseequiv";
    }
    void listoptions() override {
        abstractrandomgraphsfeature::listoptions();
        *_os << "\t" << "<dim>: \t\t\t\t dimension of the graph\n";
        *_os << "\t" << "<edgecount>: \t\t edge count, where probability is <edgecount>/maxedges, maxedges = (dim-choose-2)\n";
        *_os << "\t" << "<outof>: \t\t\t how many samples to take\n";
        *_os << "\t" << "<randomalgorithm>:\t which algorithm to use, standard options are:\n";
        for (int n = 0; n < rgs.size(); ++n) {
            *_os << "\t\t\"" << rgs[n]->shortname() << "\": " << rgs[n]->name << "\n";
        }
    }

    legacysamplerandomgraphsfeature( std::istream* is, std::ostream* os, workspace* ws ) : abstractrandomgraphsfeature( is, os, ws) {}

    void execute(const std::vector<std::string>& args) override {
        int outof = 1000;
        int dim = 5;
        double edgecnt = dim*(dim-1)/4.0;
        //std::vector<abstractparameterizedrandomgraph> rs {};
        int rgsidx = 0;
        std::vector<std::string> rgparams {};

        std::vector<std::pair<std::string,std::string>> parsedargs = cmdlineparseiterationtwo(args);
        if (parsedargs.size() >= 1 && parsedargs[0].first == "default" && is_number(parsedargs[0].second)) {
            dim = std::stoi(parsedargs[0].second);
        }
        if (parsedargs.size() >= 2 && parsedargs[1].first == "default" && is_number(parsedargs[1].second)) {
            edgecnt = std::stof(parsedargs[1].second);
        }
        if (parsedargs.size() >= 3 && parsedargs[2].first == "default" && is_number(parsedargs[2].second)) {
            outof = std::stoi(parsedargs[2].second);
        }

        for (VERTEX_t i = 0; i < parsedargs.size(); ++i) {
            if (parsedargs[i].first == "default" || parsedargs[i].first == "r") {
                std::vector<std::pair<std::string,std::vector<std::string>>> parsedargs2 = cmdlineparseiterationthree(parsedargs[i].second);
                for (int k = 0; k < parsedargs2.size(); ++k) {
                    for (int l = 0; l < rgs.size(); ++l) {
                        if (parsedargs2[k].first == rgs[l]->shortname()) {
                            rgsidx = l;
                            rgparams = parsedargs2[k].second;
                            //for (int k = 0; k < rgparams.size(); ++k)
                            //    std::cout << "rgparam " << rgparams[k] << ", ";
                            //std::cout << "\n";

                        }
                    }
                }
            }
        }

        if (rgparams.size() > 0 && is_number(rgparams[0]))
            dim = stoi(rgparams[0]);
        if (rgparams.size() > 1) // what is function to check if double
            edgecnt = std::stof(rgparams[1]);
        if (rgparams.size() > 2 && is_number(rgparams[2]))
            outof = stoi(rgparams[2]);
        //if (legacyrandomgraph<abstractrandomgraph>* larg = dynamic_cast<legacyrandomgraph<abstractrandomgraph>*>(rgs[rgsidx])) {
        //    std::cout << "LEGACY ARG\n";
        if (rgparams.empty()) {
            rgparams.clear();
            rgparams.resize(3);
            rgparams[0] = std::to_string(dim);
            rgparams[1] = std::to_string(edgecnt);
            rgparams[2] = std::to_string(outof);
        }
        rgs[rgsidx]->setparams(rgparams);


        // unsigned const thread_count = 1;

        int cnt = 0;
        const double section = double(outof) / double(thread_count);
        std::vector<std::future<int>> t;
        t.resize(thread_count);
        for (int m = 0; m < thread_count; ++m) {
            const int startidx = int(m*section);
            const int stopidx = int((m+1.0)*section);
            t[m] = std::async(&samplematchingrandomgraphs,rgs[rgsidx],rgparams,stopidx-startidx);
        }
        for (int m = 0; m < thread_count; ++m)
        {
            cnt += t[m].get();
        }



        // int cnt = samplematchingrandomgraphs(rgs[rgsidx],dim,edgecnt, outof);
            // --- yet a third functionality: randomly range over connected graphs (however, the algorithm should be checked for the right sense of "randomness"
            // note the simple check of starting with a vertex, recursively obtaining sets of neighbors, then checking that all
            // vertices are obtained, is rather efficient too.
            // Note also this definition of "randomness" is not correct: for instance, on a graph on three vertices, it doesn't run all the way
            //  up to and including three edges; it stops as soon as the graph is connected, i.e. at two vertices.



        auto wi = new legacysamplerandommatchinggraphsitem;
        wi->dim = dim;
        wi->cnt = cnt;
        wi->outof = outof;
        wi->name = _ws->getuniquename(wi->classname);

        wi-> percent = ((double)wi->cnt / (double)wi->outof);
        wi->rgname = rgs[rgsidx]->name;
        _ws->items.push_back(wi);

        // to do: add a work item class and feature that announces which random alg was used to produce the graphs

    }

};

class randomgraphsfeature : public abstractrandomgraphsfeature {
public:
    std::string cmdlineoption() override {
        return "r";
    }
    std::string cmdlineoptionlong() override {
        return "outputrandomgraphs";
    }

    void listoptions() override {
        abstractrandomgraphsfeature::listoptions();
        *_os << "\t" << "<dim>: \t\t\t\t dimension of the graph\n";
        *_os << "\t" << "<edgecount>: \t\t edge count, where probability is <edgecount>/maxedges, maxedges = (dim-choose-2)\n";
        *_os << "\t" << "<count>: \t\t\t how many random graphs to output to the workspace\n";
        *_os << "\t" << "p=<f>:\t percentage in place of <edgecount>, 0<=f<=1 (must be in position of <edgecount>: second of the three inputs\n";
        *_os << "\t" << "<randomalgorithm>:\t which algorithm to use, standard options are r1,...,r5:\n";
        for (int n = 0; n < rgs.size(); ++n) {
            *_os << "\t\t\"" << rgs[n]->shortname() << "\": " << rgs[n]->name << "\n";
        }
    }

    randomgraphsfeature( std::istream* is, std::ostream* os, workspace* ws ) : abstractrandomgraphsfeature( is, os, ws) {}

    void execute(const std::vector<std::string>& args) override {
        abstractrandomgraphsfeature::execute(args);
        int dim = 5;
        //std::vector<abstractparameterizedrandomgraph> rs {};
        int rgsidx = 0;
        std::vector<std::string> rgparams {};
        long int cnt = 100; // the default count when count is omitted
        double edgecnt = dim*(dim-1)/4.0;
        std::vector<std::pair<std::string,std::string>> parsedargs = cmdlineparseiterationtwo(args);

        // find which randomizer is chosen
        bool found = false;
        for (VERTEX_t i = 0; i < parsedargs.size(); ++i) {
            if (i == 0) // require randomizer name to appear first
            {
                if (parsedargs[i].first == "default" || parsedargs[i].first == "r") {
                    std::vector<std::pair<std::string,std::vector<std::string>>> parsedargs2 = cmdlineparseiterationthree(parsedargs[i].second);
                    for (int k = 0; k < parsedargs2.size(); ++k) {
                        for (int l = 0; l < rgs.size(); ++l) {
                            if (parsedargs2[k].first == rgs[l]->shortname()) {
                                rgsidx = l;
                                found = true;
                                // rgparams = parsedargs2[k].second;
                                //for (int k = 0; k < rgparams.size(); ++k)
                                //    std::cout << "rgparam " << rgparams[k] << ", ";
                                //std::cout << "\n";

                            }
                        }
                    }
                }
            }
            rgparams.push_back(parsedargs[i].second);
        }
        if (!found)
            rgparams.insert(rgparams.begin(),rgs[0]->shortname());
        if (rgparams.size() > 1 && is_number(rgparams[1]))
            dim = stoi(rgparams[1]);
        if (rgparams.size() > 2) // what is function to check if double
            edgecnt = std::stof(rgparams[2]);
        if (rgparams.size() > 3 && is_number(rgparams[rgparams.size()-1]))
            cnt = stoi(rgparams[rgparams.size()-1]);
        for (VERTEX_t i = 0; i < parsedargs.size(); ++i) {
            auto p = parsedargs[i];
            if (p.first == "p") {
                double f = std::stof(p.second);
                if (f >= 0 && f <= 1)
                {
                    edgecnt = std::stof(p.second) * nchoosek(dim,2);
                    if (rgparams.size()<3)
                        rgparams.resize(3);
                    rgparams[2] = std::to_string(edgecnt);
                }
            }
        }

        //if (legacyrandomgraph<abstractrandomgraph>* larg = dynamic_cast<legacyrandomgraph<abstractrandomgraph>*>(rgs[rgsidx])) {
        //    std::cout << "LEGACY ARG\n";
        if (rgparams.empty()) {
            rgparams.clear();
            rgparams.resize(4);
            rgparams.push_back(rgs[0]->shortname());
            rgparams[1] = std::to_string(dim);
            rgparams[2] = std::to_string(edgecnt);
            rgparams[3] = std::to_string(cnt);
        }
        if (rgparams.size()<4)
        {
            rgparams.push_back(std::to_string(cnt));
            if (rgparams.size()<3)
            {
                rgparams.push_back(std::to_string(edgecnt));
                if (rgparams.size()<2)
                {
                    rgparams.push_back(std::to_string(dim));
                    if (rgparams.size()<1)
                        rgparams.push_back(rgs[0]->shortname());
                }
            }
        }
        rgs[rgsidx]->setparams(rgparams);

        std::vector<graphtype*> gv {};
        // gv.resize(cnt);
#ifdef THREADED7
        unsigned const thread_count = std::thread::hardware_concurrency();
        //unsigned const thread_count = 1;

        // Note: MUST play safe in the abstractrandomgraph class so it won't contend

        std::vector<std::future<std::vector<graphtype>>> t {};
        t.resize(thread_count);
        for (VERTEX_t j = 0; j < thread_count; ++j) {
            t[j] = std::async(&randomgraphs,rgs[rgidx],dim,edgecnt,int(double(cnt)/double(thread_count)));
        }
        std::vector<std::vector<graphtype>> gvv {};
        gvv.resize(thread_count);
        for (VERTEX_t j = 0; j < thread_count; ++j) {
            gvv[j] = t[j].get();
        }
        for (VERTEX_t j = 0; j < thread_count; ++j) {
            for (VERTEX_t i = 0; i < gvv[j].size(); ++i) {
                gv.push_back(gvv[j][i]);
            }

        }
#else

        //gv = randomgraphs(rgs[rgidx],dim,edgecnt,cnt);

#endif


/*
        std::vector<std::future<neighbors>> t {};
        t.resize(gv.size());
        for (VERTEX_t j = 0; j < gv.size(); ++j) {
            t[j] = std::async(&computeneighborslist,gv[j]);
        }
        std::vector<neighbors> nv {};
        nv.resize(gv.size());
        for (VERTEX_t j = 0; j < gv.size(); ++j) {
            nv[j] = t[j].get();
        }
        for (VERTEX_t j = 0; j < gv.size(); ++j) {
            auto wi = new graphitem;
            wi->g.dim = gv[j].dim;
            wi->g.adjacencymatrix = gv[j].adjacencymatrix;
            wi->ns = nv[j];
            wi->name = _ws->getuniquename(wi->classname);
            _ws->items.push_back(wi);
        }


*/

        rgs[rgsidx]->thread_count = thread_count;
        gv = randomgraphs(rgs[rgsidx],rgparams,cnt);
        auto wi = new randomgraphsitem(rgs[rgsidx]);
        for (auto p : rgparams) {
            wi->ps.push_back(p);
        }
        _ws->items.push_back(wi);

        /*
        auto starttime = std::chrono::high_resolution_clock::now();
        std::vector<std::chrono::time_point<std::chrono::system_clock>> starray {};
*/
        //int s = _ws->items.size();

        //_ws->items.resize(s + cnt);

        std::vector<std::string> vertexlabels {};
        char ch = 'a';
        int idx = 1;
        for (VERTEX_t i = 0; i < dim; ++i) {
            if (idx == 1)
                vertexlabels.push_back( std::string{ ch++ });
            else
                vertexlabels.push_back(std::string{ch++} + std::to_string(idx));
            if (ch == 'z') {
                idx++;
                ch = 'a';
            }
        }

#ifdef CUDAFORCOMPUTENEIGHBORSLISTENMASSE

        std::vector<neighborstype*> nsv;
        nsv.resize(cnt);
        CUDAcomputeneighborslistenmassewrapper(gv,nsv);

        for (VERTEX_t i = 0; i < cnt; ++i)
        {
            auto wi = new graphitem;
            wi->ns = nsv[i];
            wi->g = gv[i];
            wi->name = _ws->getuniquename(wi->classname);
            gv[i]->vertexlabels = vertexlabels;
            _ws->items.push_back( wi );
        }

#else
        lastbin.prefix = this->cmdlineoption(); // tedious unable to do this in constructor of binclass
        lastbin.inc();
        for (VERTEX_t i = 0; i < cnt; ++i) {
            auto wi = new graphitem;
            wi->ns = new neighbors(gv[i]);
            wi->g = gv[i];
            wi->name = _ws->getuniquename(wi->classname);
            wi->bin = lastbin;
            gv[i]->vertexlabels = vertexlabels;
            _ws->items.push_back( wi );
        }
#endif
/*        for (VERTEX_t i = 0; i < cnt; ++i) {
            _ws->items[s+i]->name = _ws->getuniquename(_ws->items[s+i]->classname);
        }*/
/*        for (VERTEX_t i =1; i < starray.size(); ++i) {
            std::cout << (starray[i]- starray[i-1])/1000000.0 << ",";
        }
        std::cout << "\n";*/
    }

    ~randomgraphsfeature() {
        /*
        for (int n = 0; n < _ws->items.size(); ++n) {
            _ws->items[n]->freemem();  // figure out if this is a memory leak
            delete _ws->items[n];
        }
        _ws->items.clear();
        */ // handled by main
    }
};



#endif //FLAGCALC_FEATURE_LR_H