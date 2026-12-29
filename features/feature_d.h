//
// Created by peter on 2026-12-29.
//

#ifndef FLAGCALC_FEATURE_D_H
#define FLAGCALC_FEATURE_D_H
#include <iosfwd>
#include <iostream>

#include "feature.h"


inline int openfcgfileandgetcount(std::ostream* _os, std::string filename)
{
    std::ifstream ifs;
    std::istream* is = &ifs;
    *_os << "Opening file " << filename << "\n";
    ifs.open(filename);
    if (!ifs) {
        std::cout << "Couldn't open file for reading \n";
        return 0;
    }
    bool done;
    std::string item;
    int ENDcnt = 0;
    done = !(*is >> item);
    while (!done)
    {
        if (item == "END" || item == "###") {
            ENDcnt++;
        }
        done = !(*is >> item);
    }
    ifs.close();
    return ENDcnt / 2;
}





class readgraphsfeature : public feature {
protected:
    binclass lastbin;


public:
    std::string cmdlineoption() { return "d"; }
    std::string cmdlineoptionlong() { return "readgraphs"; }
    readgraphsfeature( std::istream* is, std::ostream* os, workspace* ws ) : feature( is, os, ws) {
        //cmdlineoption = "d";
        //cmdlineoptionlong = "readgraphs";
        lastbin.number = -1;
        lastbin.name = "";
    }

    void listoptions() override {
        feature::listoptions();
        *_os << "\t" << "<filename>: \t input filename, or \"std::cin\"; <filename> can be repeated any number of times\n";
        *_os << "\t" << "f=\"<graph>\": \t reads the graph from the command line that is enclosed in quotes\n";

    }


    void execute(const std::vector<std::string>& args) override {
        lastbin.prefix = this->cmdlineoption();
        lastbin.inc();
        auto parsedargs = cmdlineparseiterationtwo(args);
        for (VERTEX_t i = 0; i < parsedargs.size(); ++i)
        {
            if (parsedargs[i].first == "f")
            {
                graphitem* gi = new graphitem();
                gi->g = igraphstyle({parsedargs[i].second});
                gi->ns = new neighbors(gi->g);
                gi->name = _ws->getuniquename(gi->classname);
                gi->bin = lastbin;
                _ws->items.push_back(gi);

                /*
                int dim = gi->ns->g->dim;
                FP* fp = (FP*)malloc(dim*sizeof(FP));
                for (int k = 0; k < dim; ++k) {
                    fp[k].v=k;
                    fp[k].ns = nullptr;
                    fp[k].nscnt = dim;
                    fp[k].parent = nullptr;
                    fp[k].invert = gi->ns->degrees[j] >= (dim+1)/2;
                }
                takefingerprint(gi->ns,fp,dim);

                fps.push_back(fp);
                nss.push_back(gi->ns);
                dims.push_back(dim);*/
                continue;

            }
        }
        int filenameidx = 0;
        bool oncethrough = true;
        while ((args.size() <= 1 && oncethrough) || filenameidx < args.size()-1)
        {
            if (parsedargs.size() > filenameidx)
                if (parsedargs[filenameidx].first == "f") {
                    filenameidx++;
                    continue;
                }
            filenameidx++;
            oncethrough = false;
            std::ifstream ifs;
            std::istream* is = &std::cin;
            std::ostream* os = _os;
            if ((args.size() > filenameidx) && (args[filenameidx] != "std::cin")) {
                std::string path = globalcfg->configMap.dirs.testgraph_dir;
                auto filename = args[filenameidx];
                filename = ensure_path(filename, path).string();

                *_os << "Opening file " << filename << "\n";
                ifs.open(filename);
                if (!ifs) {
                    std::cout << "Couldn't open file for reading \n";
                    return;
                }
                is = &ifs;
            } else {
                std::cout << "Using std::cin for input\n"; // recode so this is possible
            }

            openfcgfileandobtaingraphs(ifs, nullptr, _ws, true);

        }
    }

};



#endif //FLAGCALC_FEATURE_D_H