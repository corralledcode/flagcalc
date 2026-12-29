//
// Created by peter on 2026-12-29.
//

#ifndef FLAGCALC_FEATURE_G_H
#define FLAGCALC_FEATURE_G_H
#include <string>

#include "feature.h"


class writegraphsfeature: public feature {
public:
    std::string ofname {};
    std::string cmdlineoption() {
        return "g";
    }
    std::string cmdlineoptionlong() {
        return "writegraphs";
    }

    void listoptions() override {
        feature::listoptions();
        *_os << "\t" << "<filename>: \t writes machine-readable graphs to output filename \n";
        *_os << "\t\t\t\t\t or \"std::cout\"\n";
        *_os << "\t" << "\"o=<filename>\":" << "\t same as just a filename\n";
        *_os << "\t" << "\"append\":" << "\t\t Appends to an existing file (default)\n";
        *_os << "\t" << "\"overwrite\":" << "\t Overwrites if file exists already\n";
        *_os << "\t" << "\"" << CMDLINE_ENUMISOSSORTED << "\":" << "\t\t Outputs one graph per fingerprint-equivalence class\n";
        *_os << "\t" << "\"passed\":" << "\t\t Outputs only graphs that pass the last (or parameterized) criterion\n";
    }


    writegraphsfeature( std::istream* is, std::ostream* os, workspace* ws ) : feature( is, os, ws) {}

    void execute(const std::vector<std::string>& args) override {
        std::ofstream ofs;
        bool ofsrequiresclose = false;
        bool append = true;
        bool overwrite = false;
        bool sortedbool = false;
        bool passed = false;
        std::vector<std::string> passedargs {};
        std::vector<std::pair<std::string,std::string>> cmdlineoptions = cmdlineparseiterationtwo(args);
        for (int n = 0; n < cmdlineoptions.size(); ++n) {
            if (cmdlineoptions[n].first == "default" && cmdlineoptions[n].second == "append") {
                append = true;
                overwrite = false;
                continue;
            }
            if (cmdlineoptions[n].first == "default" && cmdlineoptions[n].second == "overwrite") {
                append = false;
                overwrite = true;
                continue;
            }
            if (cmdlineoptions[n].first == "default") {
                auto parsedargs2 = cmdlineparseiterationthree(cmdlineoptions[n].second);
                bool found = false;
                for (auto p : parsedargs2)
                {
                    if (p.first == CMDLINE_PASSED)
                    {
                        passed = true;
                        passedargs = p.second;
                        found = true;
                        break;
                    }
                }
                if (found)
                    continue;
            }
            if (cmdlineoptions[n].first == "o") {
                ofname = cmdlineoptions[n].second;
                std::string path = globalcfg->configMap.dirs.graphout_dir;
                ofname = ensure_path(ofname, path).string();
                continue;
            }
            if (cmdlineoptions[n].first == "default" && cmdlineoptions[n].second == CMDLINE_ENUMISOSSORTED) {
                sortedbool = true;
                continue;
            }
            if (cmdlineoptions[n].first == "default" && cmdlineoptions[n].second == CMDLINE_ALL) {
                sortedbool = false;
                continue;
            }

            if (cmdlineoptions[n].first == "default") {
                ofname = cmdlineoptions[n].second;
                continue;
            }
        }
        if (ofname != "") {
            if (ofname != "std::cout") {
                std::ifstream infile(ofname);
                if (infile.good() && !(append || overwrite)) {
                    std::cout << "Graph machine-readable output file " << ofname << " already exists; use option \"append\" to append it or option \"overwrite\" to overwrite.\n";
                    return;
                }
                if (append)
                {
                    ofs.open(ofname,  std::ios::app);
                    std::time_t result = std::time(nullptr);
                    ofs << "\n/* APPEND BEGINS: " << std::asctime(std::localtime(&result)) << " */\n";
                }
                if (!append && overwrite)
                    ofs.open(ofname, std::ios::trunc);
                if (!ofs) {
                    std::cout << "Couldn't open file for writing \n";
                    return;
                }
                _os = &ofs;
                ofsrequiresclose = true;
            } else {
                _os = &std::cout;
            }
        } else
            _os = &std::cout;

        bool first = true;

        std::vector<int> items {};
        for (VERTEX_t i = 0; i < _ws->items.size(); ++i) {
            auto wi = _ws->items[i];
            if (wi->classname == "GRAPH") {
                if (graphitem* gi = dynamic_cast<graphitem*>(wi))
                    if (!passed)
                        items.push_back(i); // default to working with all graphitems
                    else
                    {
                        bool accept = true; // default to logical AND
                        if (passedargs.size() == 0)
                            accept = (gi->boolitems.size()>0) && gi->boolitems[gi->boolitems.size()-1]->value;
                        for (auto a : passedargs)
                        {
                            if (is_number(a))
                            {
                                int j = stoi(a);
                                if (j >= 0 && j < gi->boolitems.size())
                                    accept = accept && gi->boolitems[j]->value;
                                else
                                    if (j < 0 && gi->boolitems.size() + j >= 0)
                                        accept = accept && gi->boolitems[gi->boolitems.size() + j]->value;
                            } else
                            {
                                for (auto bi : gi->boolitems)
                                {
                                    if (bi->name() == a)
                                        accept = accept && bi->value;
                                }
                            }

                        }
                        if (accept)
                        {
                            items.push_back(i);
                        }

                    }
            }
        }


        int sortedcnt = 0;
        std::vector<int> eqclass {};
        if (sortedbool) {
            if (items.size()==0) {
                std::cout << "No graphs to enumerate isomorphisms over\n";
                return;
            }

            eqclass.push_back(0);
            for (int m = 0; m < items.size()-1; ++m) {
                if (graphitem* gi = dynamic_cast<graphitem*>(_ws->items[items[m]])) {

                    bool found = false;
                    for (int r = 0; !found && (r < gi->intitems.size()); ++r) {
                        if (gi->intitems[r]->name() == "FP") {
                            if (fpoutcome* fpo = dynamic_cast<fpoutcome*>(gi->intitems[r])) {
                                if (fpo->value == 1) {
                                    eqclass.push_back(m+1);
                                }
                                found = true;
                                sortedcnt++;
                            } else {
                                std::cout << "Bad cast to fpoutcome (checked by dynamic_cast)\n";
                            }
                        }
                    }
                } else {
                    std::cout << "Bad cast to graphitem (checked by dynamic_cast)\n";
                }
            }
        } else {
            for (int m = 0; m < items.size(); ++m) {
                eqclass.push_back(m);
            }
        }


        for (VERTEX_t i = 0; i < eqclass.size(); ++i) {
            if (graphitem* gi = dynamic_cast<graphitem*>(_ws->items[items[eqclass[i]]])) {
                if (sortedbool)
                {
                    int eqclasssize;
                    if (i == eqclass.size()-1)
                        eqclasssize = sortedcnt -eqclass[i] + 1;
                    else
                        eqclasssize = eqclass[i+1]-eqclass[i];
                    gi->intitems.push_back(new genericgraphoutcome<LONGINT>("eqclasssize","Equivalence class size",gi,eqclasssize));
                }
/*
                if (passed)
                {
                    bool accept = true; // default to logical AND
                    if (passedargs.size() == 0)
                        accept = (gi->boolitems.size()>0) && gi->boolitems[gi->boolitems.size()-1]->value;
                    for (auto a : passedargs)
                    {
                        if (is_number(a))
                        {
                            int j = stoi(a);
                            if (j >= 0 && j < gi->boolitems.size())
                                accept = accept && gi->boolitems[j]->value;
                            else
                                if (j < 0 && gi->boolitems.size() + j >= 0)
                                    accept = accept && gi->boolitems[gi->boolitems.size() + j]->value;
                        } else
                        {
                            for (auto bi : gi->boolitems)
                            {
                                if (bi->name() == a)
                                    accept = accept && bi->value;
                            }
                        }

                    }
                    if (accept)
                    {
                        if (!first)
                            *_os << "\n";
                        gi->osmachinereadablegraph(*_os);
                    }
                } else
                {

                */
                    if (!first)
                        *_os << "\n";
                    gi->osmachinereadablegraph(*_os);
                // }
                first = false;
            } else {
                std::cout << "Bad cast to graphitem* \n";
            }
        }



        if (ofsrequiresclose)
            ofs.close();

    }

};



#endif //FLAGCALC_FEATURE_G_H