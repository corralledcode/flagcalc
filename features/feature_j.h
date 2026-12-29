//
// Created by peter on 2026-12-29.
//

#ifndef FLAGCALC_FEATURE_J_H
#define FLAGCALC_FEATURE_J_H
#include "feature.h"


class threadsfeature : public feature {
public:
    std::vector<feature*> featureslist {};
    std::string cmdlineoption() {return "j";};
    std::string cmdlineoptionlong() {return "threads";};
    void listoptions() override {
        feature::listoptions();
        *_os << "  <n>" << " global set thread count" << " \t\t \n";
        *_os << "  p=<f>" << " global set thread portion (0 < f <= 1)" << " \t\t \n";
    }
    void execute(const std::vector<std::string>& args) {
        std::vector<std::pair<std::string,std::string>> cmdlineoptions = cmdlineparseiterationtwo(args);
        int cnt = 1;
        for (int n = 0; n < cmdlineoptions.size(); ++n) {
            if (cmdlineoptions[n].first == "p") {
                double f = stod(cmdlineoptions[n].second);
                double availthreads = (double)std::thread::hardware_concurrency();
                if (0 < f && f <= 1)
                    cnt = (int)(availthreads * f);
                else
                    cnt = 1;
                continue;
            }
            if (cmdlineoptions[n].first == "default") {
                cnt = stoi(cmdlineoptions[n].second);
                continue;
            }
        }
        for (auto f : featureslist)
            f->setthread_count(cnt);
        global_thread_count = cnt;
        *_os << "Threads globally: " << cnt << "\n";
    }
    threadsfeature( std::istream* is, std::ostream* os, workspace* ws ) : feature(is,os,ws) {}

};



#endif //FLAGCALC_FEATURE_J_H