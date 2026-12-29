//
// Created by peter on 2026-12-29.
//

#ifndef FLAGCALC_FEATURE_H_H
#define FLAGCALC_FEATURE_H_H

#include "feature.h"


class userguidefeature : public feature
{
public:
    std::vector<feature*> featureslist {};
    std::string cmdlineoption() {return "h";};
    std::string cmdlineoptionlong() { return "userguide";};
    void listoptions() override {
        feature::listoptions();
        *_os << "  " << "(this feature)\n";
    }
    virtual void execute(const std::vector<std::string>& args) {
        feature::execute(args);
        std::vector<std::pair<std::string,std::string>> cmdlineoptions = cmdlineparseiterationtwo(args);
        bool found = false;
        for (int n = 0; n < cmdlineoptions.size(); ++n)
        {
            if (cmdlineoptions[n].first == "default")
                for (VERTEX_t i = 0; i < featureslist.size(); ++i)
                    if (featureslist[i]->cmdlineoption() == cmdlineoptions[n].second)
                    {
                        featureslist[i]->listoptions();
                        found = true;
                    }
        }
        if (!found) // default to listing all features help output
            for (int n = 0; n < featureslist.size(); ++n) {
                featureslist[n]->listoptions();
            }
    };
    userguidefeature( std::istream* is, std::ostream* os, workspace* ws ) : feature(is,os,ws) {}
};


#endif //FLAGCALC_FEATURE_H_H