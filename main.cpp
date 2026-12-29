
// #include "config.h"
#include <chrono>
#include <iostream>

#include "types/graphs.h"
#include <fstream>

#include "features/feature_P.h"
#include "features/feature_j.h"
#include "features/feature_C.h"
#include "features/feature_+.h"
#include "features/feature_a.h"
#include "features/feature_c.h"
#include "features/feature_d.h"
#include "features/feature_f.h"
#include "features/feature_g.h"
#include "features/feature_h.h"
#include "features/feature_i.h"
#include "features/feature_Lr.h"
#include "features/feature_p.h"
#include "features/feature_R.h"
#include "features/feature_u.h"
#include "features/feature_v.h"
#include "features/feature_w.h"


#ifdef FLAGCALC_CUDA
#include <cuda_runtime.h>
#endif

#include "asymp.h"
#include "prob.h"
#include "verboseio.h"
#include "features/feature.h"
#include "workspace.h"
#include <cstring>


int main(int argc, char* argv[]) {

    workspace* ws = new workspace();

    globalcfg = new configfeature(&std::cin,&std::cout,ws);
    globalcfg->configMap.exeName = argv[0];
    globalcfg->execute({});

    auto gj = new threadsfeature(&std::cin,&std::cout,ws);
    auto ug = new userguidefeature(&std::cin, &std::cout,ws);
    auto rg = new readgraphsfeature(&std::cin, &std::cout,ws);
    auto ei = new enumisomorphismsfeature(&std::cin, &std::cout,ws);
    auto cf = new cmpfingerprintsfeature(&std::cin, &std::cout,ws);
    auto lsr = new legacysamplerandomgraphsfeature(&std::cin, &std::cout,ws);
    auto sr = new samplegraphsfeature(&std::cin, &std::cout,ws);
    auto cg = new comparegraphsfeature(&std::cin, &std::cout,ws);
    // auto mt = new mantelstheoremfeature(&std::cin,&std::cout,ws);
    // auto mv = new mantelsverifyfeature(&std::cin,&std::cout, ws);
    auto vb = new verbosityfeature(&std::cin,&std::cout, ws);
    auto _sb = new _sandboxfeature(&std::cin,&std::cout, ws);
    auto pr = new randomgraphsfeature(&std::cin,&std::cout, ws);
    auto cw = new clearworkspacefeature(&std::cin, &std::cout,ws);
    auto cc = new checkcriterionfeature(&std::cin, &std::cout,ws);
    auto wg = new writegraphsfeature(&std::cin, &std::cout,ws);
    auto sbg = new populatesubobjectfeature(&std::cin, &std::cout,ws);
    auto pd = new pairwisedisjointrandomfeature(&std::cin,&std::cout, ws);
    auto wng = new winnowgraphsfeature(&std::cin, &std::cout, ws);


    std::vector<feature*> featureslist {};
    featureslist.push_back(vb);
    featureslist.push_back(globalcfg);
    featureslist.push_back(gj);
    featureslist.push_back(ug);
    featureslist.push_back(rg);
    featureslist.push_back(ei);
    featureslist.push_back(cf);
    featureslist.push_back(lsr);
    featureslist.push_back(sr);
    featureslist.push_back(cg);
    // featureslist.push_back(mt);
    // featureslist.push_back(mv);
    featureslist.push_back(_sb);
    featureslist.push_back(pr);
    featureslist.push_back(cw);
    featureslist.push_back(cc);
    featureslist.push_back(wg);
    featureslist.push_back(sbg);
    featureslist.push_back(pd);
    featureslist.push_back(wng);

    ug->featureslist = featureslist;
    gj->featureslist = featureslist;

    std::vector<std::vector<std::string>> args {};

    int i = 1;
    std::vector<std::string> tmpv {};

    // add a few lines to implement DEFAULTCMDLINE

    while (i < argc) {
        std::vector<std::string> newargs {};
        if (std::strlen(argv[i])>1 && argv[i][0] == '-'&& argv[i][1] == '-') {
            if (tmpv.size() > 0)
                args.push_back(tmpv);
            tmpv.clear();

            char* longname = new char[std::strlen(argv[i])];
            std::strcpy( longname, &argv[i][2]);
            tmpv.push_back(longname);
            ++i;
            delete longname;

            // tmpv.emplace_back(&argv[i][2]);
            // ++i;
        } else {
            if (std::strlen(argv[i])>0 && argv[i][0] == '-') {
                if (tmpv.size() > 0)
                    args.push_back(tmpv);
                tmpv.clear();
                std::string shortname;
                shortname = argv[i][1];
                tmpv.push_back(shortname);
                ++i;
            } else {
                if (tmpv.size() > 0)
                    tmpv.push_back(argv[i]);
                else {
                    tmpv.push_back( DEFAULTCMDLINESWITCH );
                    tmpv.push_back(argv[i]);
                }
                ++i;
            }
        }

    }

    if (tmpv.size()>0)
        args.push_back(tmpv);

    //   test code to ensure right parsing of the command line switches
    // for (VERTEX_t i = 0; i < args.size(); ++i) {
    //     for (VERTEX_t j = 0; j < args[i].size(); ++j) {
    //         std::cout << "args " << i<<", "<<j<<": "<<args[i][j]  << "\n";
    //     }
    // }
    // return 0;
    //


    for (size_t i = 0; i < args.size(); ++i) {
        int f = 0; // note that this setup defaults to the most recently added feature in the list above
        for (int n = 0; n < featureslist.size(); ++n) {
            if (featureslist[n]->cmdlineoption()[0] == args[i][0][0] || featureslist[n]->cmdlineoptionlong() == args[i][0]) {
                f = n;
            }
        }

        auto starttime = std::chrono::high_resolution_clock::now();

        featureslist[f]->execute(args[i]);

        auto stoptime = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(stoptime - starttime);

        timedrunitem* tr = new timedrunitem();
        tr->duration = duration.count();
        tr->name = ws->getuniquename(tr->classname);
//        if (ws->items.size()>0) {
//            tr->name = "TimedRun" +  ws->items[ws->items.size()-1]->name;
//        }
        ws->items.push_back(tr);
    }

    for (int n = 0; n < featureslist.size(); ++n) {
        delete featureslist[n];
    }
    globalcfg = nullptr;

    for (int n = 0; n < ws->items.size(); ++n) {
        ws->items[n]->freemem();  // figure out if this is a memory leak
        delete ws->items[n];
    }
    delete ws;

    return 0;

}



