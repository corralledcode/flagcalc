//
// Created by peter on 2026-12-29.
//

#ifndef FLAGCALC_FEATURE_W_H
#define FLAGCALC_FEATURE_W_H
#include <string>

#include "feature.h"


class winnowgraphsfeature : public feature
{
public:
    std::string cmdlineoption() { return "w"; }
    std::string cmdlineoptionlong() { return "winnowgraphs"; }
    winnowgraphsfeature( std::istream* is, std::ostream* os, workspace* ws ) : feature( is, os, ws) {
    }

    void listoptions() override {
        feature::listoptions();
        *_os << "\t" << "passed: \t winnow all but those passing last criterion\n";
        *_os << "\t" << "failed: \t winnow all but those failing last criterion\n";
        *_os << "\t" << CMDLINE_ENUMISOSSORTED << ": \t winnow all but one representative from each equivalence class\n";
        *_os << "\t" << "initial=<int>: \t take the first <int> graphs and discard the rest\n";
        *_os << "\t" << "final=<int>: \t take the last <int> graphs and discard the rest\n";
        *_os << "\t" << "cnt=<int>: \t randomly take the first <int> graphs and discard the rest\n";
        *_os << "\t" << "p=<f>: \t randomly take <decimal> proportion (0 <= f <= 1)\n";
        *_os << "\t" << "i=<filename>: \t input filename. Can be repeated any number of times\n";
        *_os << "\t" << "B: \t use Bernoulli distribution (vs exact quantities)\n";

    }



    void execute(const std::vector<std::string>& args) override
    {
        WORKSPACEINDEX_t initialnumofitemstotake = EMPTY_WORKSPACEINDEX;
        WORKSPACEINDEX_t finalnumofitemstotake = EMPTY_WORKSPACEINDEX;
        WORKSPACEINDEX_t numofitemstotake = EMPTY_WORKSPACEINDEX;
        double proportiontotake = 1.0;
        bool passedbool = false;
        bool failedbool = false;
        bool sortedbool = false;
        bool Bernbool = false;
        std::vector<std::string> inputfilenames {};

        std::vector<std::pair<std::string,std::string>> cmdlineoptions = cmdlineparseiterationtwo(args);
        for (int n = 0; n < cmdlineoptions.size(); ++n)
        {
            if (cmdlineoptions[n].first == "p") {
                double f = stod(cmdlineoptions[n].second);
                if (0 <= f && f <= 1)
                    proportiontotake = f;
                else
                    proportiontotake = 1.0;
                continue;
            }
            if (cmdlineoptions[n].first == "default" && cmdlineoptions[n].second == CMDLINE_ENUMISOSSORTED)
            {
                sortedbool = true;
                continue;
            }
            if (cmdlineoptions[n].first == "default" && cmdlineoptions[n].second == CMDLINE_PASSED)
            {
                passedbool = true;
                continue;
            }
            if (cmdlineoptions[n].first == "default" && cmdlineoptions[n].second == CMDLINE_FAILED)
            {
                failedbool = true;
                continue;
            }
            if (cmdlineoptions[n].first == "initial")
            {
                int k = stoi(cmdlineoptions[n].second);
                if (k >= 0)
                {
                    initialnumofitemstotake = k;
                    proportiontotake = 0.0;
                } else
                    initialnumofitemstotake = -1;
                continue;
            }
            if (cmdlineoptions[n].first == "final")
            {
                int k = stoi(cmdlineoptions[n].second);
                if (k >= 0)
                {
                    finalnumofitemstotake = k;
                    proportiontotake = 0.0;
                } else
                    finalnumofitemstotake = -1;
                continue;
            }
            if (cmdlineoptions[n].first == "cnt")
            {
                int k = stoi(cmdlineoptions[n].second);
                if (k >= 0)
                    numofitemstotake = k;
                else
                    numofitemstotake = -1;
                continue;
            }
            if (cmdlineoptions[n].first == "i")
            {
                std::string fn = cmdlineoptions[n].second;
                std::string path = globalcfg->configMap.dirs.testgraph_dir;
                fn = ensure_path(fn,path).string();

                inputfilenames.push_back(fn);
                continue;
            }
            if (cmdlineoptions[n].first == "default" && cmdlineoptions[n].second == "B")
            {
                Bernbool = true;
                continue;
            }
        }

        // first handle passed and sorted boolean options, i.e. not input files but what's already on the workspace

        std::vector<WORKSPACEINDEX_t> items {};
        for (WORKSPACEINDEX_t i = 0; i < _ws->items.size(); ++i) {
            auto wi = _ws->items[i];
            if (wi->classname == "GRAPH") {
                if (auto gi = dynamic_cast<graphitem*>(wi))
                    if (!passedbool)
                        items.push_back(i); // default to working with all graphitems
                    else
                    {
                        bool accept = true; // default to logical AND
                        // if (passedargs.size() == 0)
                            accept = (gi->boolitems.size()>0) && gi->boolitems[gi->boolitems.size()-1]->value;
                        /*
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

                        }*/
                        if (accept)
                        {
                            items.push_back(i);
                        }

                    }
            }
        }


        WORKSPACEINDEX_t sortedcnt = 0;
        std::vector<WORKSPACEINDEX_t> eqclass {};

        if (sortedbool) {
            if (items.size()==0) {
                std::cout << "No graphs to enumerate isomorphisms over\n";
                return;
            }

            eqclass.push_back(0);
            for (int m = 0; m < items.size()-1; ++m) {
                if (auto gi = dynamic_cast<graphitem*>(_ws->items[items[m]])) {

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

        std::vector<WORKSPACEINDEX_t> graphitems {};

        for (auto i = 0; i < eqclass.size(); ++i)
            graphitems.push_back(items[eqclass[i]]);

        // ---

        // first count up how many graphs lie in the input files
        WORKSPACEINDEX_t inputfilessumtotal = 0;
        std::vector<WORKSPACEINDEX_t> inputfilecounts {};
        for (auto n = 0; n < inputfilenames.size(); ++n)
        {
            inputfilecounts.push_back(openfcgfileandgetcount(_os, inputfilenames[n]));
            inputfilessumtotal += inputfilecounts.back();
        }

        /* duplicated code now above
        for (int n = 0; n < _ws->items.size(); ++n)
        {
            auto wi = _ws->items[n];
            if (wi->classname == "GRAPH")
                if (graphitem* gi = dynamic_cast<graphitem*>(wi))
                    graphitems.push_back(n);
        }*/

        WORKSPACEINDEX_t sumtotal = graphitems.size() + inputfilessumtotal;

        // now proceed

        std::vector<WORKSPACEINDEX_t> totakefromws {};
        std::vector<std::vector<WORKSPACEINDEX_t>> totakefrominputfiles {};
        totakefrominputfiles.resize(inputfilenames.size());
        for (WORKSPACEINDEX_t k = 0; k < totakefrominputfiles.size(); ++k)
            totakefrominputfiles[k].clear();

        if (initialnumofitemstotake >= 0)
        {
            WORKSPACEINDEX_t n;
            for (n = 0; n < initialnumofitemstotake && n < graphitems.size(); ++n)
            {
                totakefromws.push_back(graphitems[n]);
            }
            for (WORKSPACEINDEX_t k = 0; k < inputfilenames.size(); ++k)
            {
                std::vector<WORKSPACEINDEX_t> inputfiletotake {};
                for (WORKSPACEINDEX_t m = 0; n < initialnumofitemstotake && m < inputfilecounts[k]; ++n, ++m)
                {
                    inputfiletotake.push_back(m);
                }
                totakefrominputfiles[k] = inputfiletotake;
            }
        }

        if (numofitemstotake == EMPTY_WORKSPACEINDEX)
            numofitemstotake = (WORKSPACEINDEX_t)(proportiontotake * (double)sumtotal);
        if (initialnumofitemstotake != EMPTY_WORKSPACEINDEX)
            numofitemstotake = numofitemstotake - initialnumofitemstotake;
        if (finalnumofitemstotake != EMPTY_WORKSPACEINDEX)
            numofitemstotake = numofitemstotake >= finalnumofitemstotake ? numofitemstotake - finalnumofitemstotake : EMPTY_WORKSPACEINDEX;


        if (numofitemstotake != EMPTY_WORKSPACEINDEX && numofitemstotake != 0)
        {
            // std::vector<int> numbers(finalnumofitemstotake >= 0 ? sumtotal - finalnumofitemstotake : sumtotal);
            // std::iota(numbers.begin(), numbers.end(), initialnumofitemstotake >= 0 ? initialnumofitemstotake : 0);

            // 2. Shuffle the vector randomly
            std::vector<WORKSPACEINDEX_t> numbers = graphitems;

            WORKSPACEINDEX_t temp = graphitems.size();
            for (auto k = 0; k < inputfilenames.size(); ++k)
            {
                for (auto l = 0; l < inputfilecounts[k]; ++l)
                    numbers.push_back(temp + l);
                temp += inputfilecounts[k];
            }

            temp = initialnumofitemstotake != EMPTY_WORKSPACEINDEX ? initialnumofitemstotake : 0;
            if (temp < numbers.size())
                numbers.erase(numbers.begin(), numbers.begin() + temp);
            temp = finalnumofitemstotake != EMPTY_WORKSPACEINDEX ? finalnumofitemstotake : 0;
            if (temp < numbers.size())
                numbers.resize( numbers.size() - temp );

            std::vector<WORKSPACEINDEX_t> out {};
            if (Bernbool)
            {
                std::vector<bool> chosen(numbers.size());

                // Set up random number generation
                std::random_device rd;
                std::mt19937 gen(rd());

                std::bernoulli_distribution d( static_cast<double>(numofitemstotake) / static_cast<double>(sumtotal) );

                // Populate the vector
                std::generate(chosen.begin(), chosen.end(), [&]() { return d(gen); });

                for (WORKSPACEINDEX_t n = 0; n < chosen.size(); ++n)
                    if (chosen[n])
                        out.push_back(numbers[n]);
            } else
            {
                std::random_device rd;
                std::mt19937 g(rd());
                std::shuffle(numbers.begin(), numbers.end(), g);

                // 3. Resize to keep only the first k elements
                numbers.resize(numofitemstotake);
                std::sort(numbers.begin(),numbers.end());
                out = numbers;
            }

            WORKSPACEINDEX_t n;
            for (n = 0; n < out.size() && !graphitems.empty() && out[n] <= graphitems[graphitems.size()-1]; ++n)
            {
                totakefromws.push_back(out[n]);
            }
            WORKSPACEINDEX_t startnumber = graphitems.size();
            for (auto k = 0; k < inputfilenames.size() && n < out.size(); ++k)
            {
                for (; n < out.size() && (out[n] - startnumber) < inputfilecounts[k]; ++n)
                    totakefrominputfiles[k].push_back(out[n]-startnumber);
                startnumber += inputfilecounts[k];
            }
        }

        if (finalnumofitemstotake != EMPTY_WORKSPACEINDEX)
        {
            WORKSPACEINDEX_t tally = finalnumofitemstotake;
            for (int k = static_cast<int>(inputfilenames.size()) - 1; k >= 0 && tally > 0; --k)
            {
                auto m = inputfilecounts[k] < tally ? 0 : inputfilecounts[k] - tally;
                for (; m < inputfilecounts[k]; ++m)
                    totakefrominputfiles[k].push_back(m);
                tally -= inputfilecounts[k];
            }
        }


        // now copy the "totake" items into _ws->items, implicitly purging/winnowing

        workspace newws;
        newws.items.clear();

        for (auto i : totakefromws)
            newws.items.push_back(_ws->items[i]);

        for (int k = 0; k < inputfilenames.size(); ++k)
        {
            std::ifstream ifs;
            *_os << "Opening file " << inputfilenames[k] << "\n";
            ifs.open(inputfilenames[k]);
            if (!ifs) {
                std::cout << "Couldn't open file for reading \n";
            } else
                openfcgfileandobtaingraphs(ifs, &totakefrominputfiles[k], &newws, false);
        }

        _ws->purgegraphs();
        _ws->copygraphs(&newws);
    }
};


#endif //FLAGCALC_FEATURE_W_H