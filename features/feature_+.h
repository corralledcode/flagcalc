//
// Created by peter on 2026-12-29.
//

#ifndef FLAGCALC_FEATURE__H
#define FLAGCALC_FEATURE__H
#include <string>

#include "feature.h"


class _sandboxfeature : public feature { // to be used to code hack jobs for testing purposes
public:
    std::string cmdlineoption() {
        return "+";
    }
    std::string cmdlineoptionlong() {
        return "sandboxfeature";
    }

    void listoptions() override {}; // don't publicize _sandboxfeature
    _sandboxfeature( std::istream* is, std::ostream* os, workspace* ws ) : feature( is, os, ws ) {
        //
    }
    void execute(const std::vector<std::string>& args) override
    {

        // 1. Instantiate once at application startup
        PluginManager plugin_manager;

        // 2. Scan your plugin folder and register all classes
        plugin_manager.loadPluginsFromDir("C:/Users/peter/CLionProjects/flagcalc/cmake-build-release/plugins");

        // 3. List available registered function names (e.g., to populate a UI menu)
        for (auto pair : plugin_manager.allAvailableFunctions()) {
            std::cout << "Loaded function: " << pair.first << "\n";
        }

        auto g = new graphtype(5);
        zerograph(g);
        auto ns = new neighborstype(g);
        g->am->view.set_edge(0,2);

        ns->computeneighborslist();

        params ps;
        ps.clear();
        // 4. Create and run a function instance by name, passing `mrecords`
        mrecords* rec;
        if (auto fn = plugin_manager.measFactory.create("epsilonm",rec)) {
            // double result = std::unique_ptr<meas> (fn->takemeas(ns,ps));
            double result = fn->takemeas(ns,ps);
            std::cout << fn->shortname << " result: " << result << "\n";
        } else {
            std::cerr << "Function not found!\n";
        }


        return;

        /*
                std::ifstream ifs;
                std::istream* is = &std::cin;
                std::ostream* os = _os;
                graphitem* gi1 = new graphitem();
                gi1->isitem(*is);
                trianglefreecriterion tf;
                std::cout << "Triangle free returns " << tf.checkcriterion(gi1->g,gi1->ns) << "\n";
        */



        std::string tmpstr {};
        std::vector<std::string> input {};
        std::cin >> tmpstr;
        while (tmpstr != "END") {
            input.push_back(tmpstr);
            std::cin >> tmpstr;
        }

        std::string f {};
        for (auto s : input)
            f += s + " ";


        const std::regex r {"\\[([[:alpha:]]\\w*)\\]"};
        std::vector<std::string> out {};
        for (std::sregex_iterator p(f.begin(),f.end(),r); p!=std::sregex_iterator{}; ++p)
        {
            out.push_back((*p)[1]);
        }
        for (auto o : out)
            std::cout << o << ", ";
        std::cout << " END\n";


        const std::regex r2 {"([[:alpha:]]\\w*)"};
        std::vector<std::string> out2 {};
        for (std::sregex_iterator p2(f.begin(),f.end(),r2); p2!=std::sregex_iterator{}; ++p2)
        {
            out2.push_back((*p2)[1]);
        }
        for (auto o : out2)
            std::cout << o << ", ";
        std::cout << " END2\n";


        // std::string replacement = "1";
        // std::string result = std::regex_replace(f,r,replacement);
        // std::cout << result << "\n";




        //auto cgs = new completegraphstyle();

        //auto vgs = new verticesgraphstyle();
        //auto ngs = new negationgraphstyle();
        //std::string outstr {};
        //bool out = cgs->applies(inputstr,&outstr);
        //std::cout << "out = " << out << ", outstr = " << outstr << "\n";

        //delete ngs;
        //delete cgs;

        // auto g = igraphstyle(input);
        // auto ns = new neighbors(g);
        // osadjacencymatrix(std::cout,g);
        // osneighbors(std::cout,ns);

//        auto tc = new forestcriterion();
//        std::cout << "tree criterion == " << tc->takemeasure(g,ns) << "\n";

//        auto cm = new connectedmeasure();
//        std::cout << "connected measure == " << cm->takemeasure(g,ns) << "\n";
//        auto cc = new connectedcriterion();
//        std::cout << "connected criterion == " << cc->takemeasure(g,ns) << "\n";

        // auto rm = new radiusmeasure();
        // auto tmp = rm->takemeasure(g,ns);
        // std::cout << "radius measure == " << tmp << "\n";

        //auto cm = new circumferencemeasure;
        // auto tmp = cm->takemeasure(g,ns);

        // auto dm = new diametermeasure;
        // auto tmp = dm->takemeasure(g,ns);
        // std::cout << "diameter measure == " << tmp << "\n";

        //delete cm;
        // std::string f {};
        // for (auto s : input)
            // f += s + " ";
        // std::vector<double> literals = {0,1,5,10,-25};
        // formulaclass* fout = parseformula(f); // don't use function names yet
        // if (fout != nullptr)
            // std::cout << "Result: " << evalformula(*fout,literals) << "\n";
        // else
            // std::cout << "Null result\n";
        // delete fout;

        // delete rm;
        // delete ns;
        // delete g;
//        delete tc;
        // delete cm;
        // delete cc;

        /*
        std::vector<std::pair<std::string,std::string>> res = cmdlineparseiterationtwo(args);
        for (VERTEX_t i = 0; i < res.size(); ++i) {
            std::cout << res[i].first << " === " << res[i].second << "\n";
            std::vector<std::pair<std::string,std::vector<std::string>>> arg = cmdlineparseiterationthree(res[i].second);
            for (VERTEX_t j = 0; j < arg.size(); ++j) {
                std::cout << "\t" << arg[j].first << " : ";
                for (auto s : arg[j].second) {
                    std::cout << s << ", " ;
                }
                std::cout << "\b\b\n";
            }
            std::cout << "\n";
        }
*/

        /*
        int dim1 = 3;
        int dim2 = 10;
        int numberofsubsets = nchoosek(dim2,dim1);
        //int* subsets = (int*)malloc(numberofsubsets*dim1*sizeof(int));
        std::vector<int> subsets {};
        enumsizedsubsets(0,dim1,nullptr,0,dim2,&subsets);

        for (int n = 0; n < numberofsubsets*dim1; n+=dim1) {
            std::cout << "n " << n <<", ";

            for (VERTEX_t i = 0; i < dim1; ++i ) {
                std::cout << subsets[n+i] << ", ";
            }
            std::cout << "\n";
        }
        //free(subsets);
*/
/*
        std::string sentence = "((NOT (3 AND (2 OR 5))) AND ((NOT -4) AND 4))";
        std::vector<bool> variables = {true,true,true,false,true,false};
        //sentence = res[0].second;
        logicalsentence ls = parsesentence(sentence);
        std::cout << "Result: " << sentence<< " evals to " << evalsentence(ls,variables) << "\n";
*/
    }

};



#endif //FLAGCALC_FEATURE__H