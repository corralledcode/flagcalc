//
// Created by peter on 2026-12-29.
//

#ifndef FLAGCALC_FEATURE_V_H
#define FLAGCALC_FEATURE_V_H
#include <string>

#include "feature.h"


class verbosityfeature : public feature {
public:
    std::string verbositylevel = "";
    std::string ofname {};
    std::string cmdlineoption() {
        return "v";
    }
    std::string cmdlineoptionlong() {
        return "verbosity";
    }

    std::vector<workitems*> verbositylevels {};

    void listoptions() override {
        feature::listoptions();
        *_os << "\t" << "<filename>: \t\t output filename, or \"std::cout\"\n";
        *_os << "\t" << "\"o=<filename>\": \t output filename, or \"std::cout\"\n";
        *_os << "\t" << "\"i=<filename>\": \t input filename (use to prepackage verbosity commands)\n";
        *_os << "\t" << "<verbosityname>: \t any levels can be listed, delimited by spaces;\n";
        *_os << "\t\t\t\t\t\t in addition to what's optionally in the input file\n";

        verbositylevels.clear();
        verbositylevels.push_back(new graphitem);
        verbositylevels.push_back(new abstractsubobjectitem(nullptr,"", ""));
        verbositylevels.push_back(new pairwisedisjointitem);
        verbositylevels.push_back(new randomgraphsitem(nullptr));
        verbositylevels.push_back(new enumisomorphismsitem);
        verbositylevels.push_back(new cmpfingerprintsitem);
        auto pad = new TypedAbstractMeas<double>(nullptr,"","");
        verbositylevels.push_back(new checkcontinuousitem<double>(*pad));
        auto pab = new TypedAbstractMeas<bool>(nullptr,"","");
        verbositylevels.push_back(new checkbooleanitem<bool>(*pab));
        auto pai = new TypedAbstractMeas<LONGINT>(nullptr,"","");
        verbositylevels.push_back(new checkdiscreteitem<LONGINT>(*pai));
        auto pas = new TypedAbstractMeas<SETITR_ptr>(nullptr,"","");
        verbositylevels.push_back(new checksetitem<SETITR_ptr>(*pas));
        auto pat = new TypedAbstractMeas<SETITR_ptr>(nullptr,"","");
        verbositylevels.push_back(new checktupleitem<SETITR_ptr>(*pat));
        auto par = new TypedAbstractMeas<std::string*>(nullptr,"","");
        verbositylevels.push_back(new checkstringitem<std::string*>(*par));
        auto pag = new TypedAbstractMeas<neighborstype*>(nullptr,"","");
        verbositylevels.push_back(new checkgraphitem<neighborstype*>(*pag));
        // auto ucg = new TypedAbstractMeas<uncastmeas>(nullptr,"","");
        // verbositylevels.push_back(new checkuncastitem<neighborstype*>(*pag));
        delete pad;
        delete pab;
        delete pai;
        delete pas;
        delete pat;
        delete par;
        delete pag;

        for (int n = 0; n < verbositylevels.size(); ++n)
           verbositylevels[n]->osverbosity(*_os);
        for (auto vl : verbositylevels)
        {
            delete vl;
        }

    }


    verbosityfeature( std::istream* is, std::ostream* os, workspace* ws ) : feature( is, os, ws) {
        //cmdlineoption = "r";
        //cmdlineoptionlong = "samplerandomgraphs";
    }

    ~verbosityfeature() {
        if (verbositylevel == "") {  // if hasn't been run yet
            std::vector<std::string> args {};
            args.push_back(cmdlineoption());
            args.push_back("std::cout");
            args.push_back(VERBOSE_DEFAULT);
            execute(args);
        }
    }
    void execute(const std::vector<std::string>& args) override {
        std::ofstream ofs;
        std::string ifname {};
        bool ofsrequiresclose = false;
        verbositylevel = "";
        std::vector<std::pair<std::string,std::string>> cmdlineoptions = cmdlineparseiterationtwo(args);
        for (int n = 0; n < cmdlineoptions.size(); ++n) {
            if (cmdlineoptions[n].first == "o") {
                ofname = cmdlineoptions[n].second;
                ofname = ensure_path(ofname,globalcfg->configMap.dirs.verbosity_dir).string();
                continue;
            }
            if (cmdlineoptions[n].first == "i") {
                ifname = cmdlineoptions[n].second;
                auto path = globalcfg->configMap.dirs.verbosity_dir;
                ifname = ensure_path(ifname,path).string();
                std::ifstream infile(ifname);
                if (infile.good()) {
                    std::ifstream ifs;
                    ifs.open(ifname, std::fstream::in );
                    while (!ifs.eof()) {
                        std::string tmp {};
                        ifs >> tmp;
                        if (verbositylevel != "") {
                            verbositylevel += " ";
                        }
                        verbositylevel += tmp;
                    }
                    ifs.close();
                    //std::cout << "Verbosity: " << verbositylevel << "\n";
                } else {
                    std::cout << "Couldn't open file for reading " << ifname << "\n";
                }
                continue;
            }
            if (cmdlineoptions[n].first == "default") {
                if (verbositylevel != "") {
                    verbositylevel += " ";
                }
                verbositylevel += cmdlineoptions[n].second;
                continue;
            }
        }
        if (verbositylevel == "")
            verbositylevel = VERBOSE_DEFAULT;
        if (ofname != "") {
            if (ofname != "std::cout") {
                std::ifstream infile(ofname);
                if (infile.good() && !verbositycmdlineincludes(verbositylevel, VERBOSE_VERBOSITYFILEAPPEND)) {
                    std::cout << "Output file " << ofname << " already exists; use verbosity \"" << VERBOSE_VERBOSITYFILEAPPEND << "\" to append it.\n";
                    return;
                }
                ofs.open(ofname,  std::ios::app);
                if (!ofs) {
                    std::cout << "Couldn't open file for writing \n";
                    return;
                } else
                {
                    std::time_t result = std::time(nullptr);
                    ofs << "\nAPPEND BEGINS: " << std::asctime(std::localtime(&result)) << "\n";
                }
                _os = &ofs;
                ofsrequiresclose = true;
            } else {
                _os = &std::cout;
            }
        } else
            _os = &std::cout;

        auto starttime = std::chrono::high_resolution_clock::now();

        for (WORKSPACEINDEX_t n = 0; n < _ws->items.size(); ++n) {
            if (verbositycmdlineincludes(verbositylevel, _ws->items[n]->verbositylevel)) {
                _ws->items[n]->ositem(*_os,verbositylevel);
            }
        }

        auto stoptime = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(stoptime - starttime);

        if (verbositycmdlineincludes(verbositylevel,VERBOSE_VERBOSITYRUNTIME))
        {
            timedrunitem* tr = new timedrunitem();
            tr->duration = duration.count();
            tr->name = "TimedRunVerbosity";
            tr->ositem(*_os,verbositylevel);
        }
        if (ofsrequiresclose)
            ofs.close();

    }

};




#endif //FLAGCALC_FEATURE_V_H