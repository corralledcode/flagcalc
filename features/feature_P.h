//
// Created by peter on 2026-12-29.
//

#ifndef FLAGCALC_FEATURE_P_H
#define FLAGCALC_FEATURE_P_H
#include "config.h"
#include "feature.h"


class configfeature : public feature {
public:
    ConfigMap configMap;
    std::string cmdlineoption() override {return "P";};
    std::string cmdlineoptionlong() { return "config";};
    void listoptions() override {
        feature::listoptions();
        *_os << "\t\ti=<filename>" << " \t\t config file name\n";
        *_os << "\t\tgp=<filename>" << " \t\t path to graphs\n";
        *_os << "\t\th=<filename>" << " \t\t header file\n";
        *_os << "\t\tspp=<filename>" << " \t\t path to stored procedures\n";
        *_os << "\t\tpp=<filename>" << " \t\t path to Python add-ons\n";
    }
    virtual void execute(const std::vector<std::string>& args) {
        feature::execute(args);
        std::vector<std::pair<std::string,std::string>> cmdlineoptions = cmdlineparseiterationtwo(args);
        std::string configfilename = std::string(APP_NAME) + "_config.json";
        for (int n = 0; n < cmdlineoptions.size(); ++n) {
            if (cmdlineoptions[n].first == "i") {
                configfilename = cmdlineoptions[n].second;
            }
        }

        configMap.dirs.home_dir = ".";
        configMap.dirs.bin_dir = "bin";
        configMap.dirs.plugins_dir = "bin/plugins";
        configMap.dirs.scripts_dir = "scripts";
        configMap.dirs.python_dir = "python";
        configMap.dirs.workspace_dir = "workspace";
        configMap.dirs.storedprocedures_dir = "storedprocedures";
        configMap.dirs.testgraph_dir = "testgraph";
        configMap.dirs.graphout_dir = "graphout";
        configMap.dirs.verbosity_dir = "verbosity";


        auto fp = getConfigFilePath(UMBRELLA_NAME, configfilename);
        ensureDefaultConfig(fp);
        configMap = loadConfig(fp);

    }
    configfeature( std::istream* is, std::ostream* os, workspace* ws ) : feature(is,os,ws) {}

};

inline void feature::execute(const std::vector<std::string>& args)
{
    setthread_count(globalcfg->configMap.maxThreads);
}



#endif //FLAGCALC_FEATURE_P_H