//
// Created by peter on 2026-12-29.
//

#ifndef FLAGCALC_FEATURE_U_H
#define FLAGCALC_FEATURE_U_H




class populatesubobjectfeature : public feature
{
protected:
    std::vector<abstractsubobjectitem*> asois {};
    std::vector<abstractsubobjectitem*(*)(graphitem*,std::string)> asoifactory {};
    std::vector<abstractparameterizedsubrandomgraph*> rgs {};
    std::vector<abstractsubobjectitem*> sois {};
    std::vector<size_t> soistypes {};

public:
    virtual void listoptions() override {
        feature::listoptions();

        *_os << "\t" << "<name>: \t\t\t first give the name of the graph to take subobjects from\n";
        *_os << "\t" << "n=\"vertices\": \t\t use the subgraph induced by the vertices listed\n";
        *_os << "\t" << "r=<rgs>(<params>): \t randomly extend the subobjects up to the parameters provided\n";
        *_os << "\t\t\t\t\t where <rgs> is one of:\n";
        for (int n = 0; n < rgs.size(); ++n)
        {
            *_os << "\t\t\"" << rgs[n]->shortname() << "\": \t" << rgs[n]->name << "\n";
        }
    }

    std::vector<abstractsubobjectitem*> subobjs {};
    std::string cmdlineoption() override {return "u";}
    std::string cmdlineoptionlong() override { return "subobject"; }
    populatesubobjectfeature( std::istream* is, std::ostream* os, workspace* ws )
        : feature( is, os, ws )
    {


        // add any new abstractrandomgraph types to the list here...

        auto rs1 = new legacyrandomsubgraph<legacystdrandomsubgraph>;
        rgs.push_back(rs1);

        // add any new abstract subobject types to the list here...

        auto (asoi1) = abstractsubobjectitemfactory<inducedsubgraphitem>;

        asoifactory.push_back(asoi1);

        for (int n = 0; n < asoifactory.size(); ++n)
        {
            asois.push_back(asoifactory[n](nullptr,""));
        }
    }

    ~populatesubobjectfeature()
    {
        for (auto a : asois)
            delete a;
        for (VERTEX_t i = 0; i < rgs.size();++i) {
            delete rgs[i];
        }
    }

    std::vector<workitems*> threadrandomgraphs( abstractparameterizedsubrandomgraph* r, const VERTEX_t i, graphitem* gi, const VERTEX_t dim, graphtype* parentgi, std::vector<VERTEX_t>* subg, const int& cnt)
    {
        std::vector<workitems*> res {};
        if (cnt <= 0)
            return res;

        auto g = r->randomgraphs(dim,parentgi,subg, cnt);
        for (auto r : g)
        {
            auto s = (*asoifactory[soistypes[i]])(gi,sois[i]->str);
            s->intvertices = *subg;
            s->g = r;
            s->ns = new neighborstype(r);
            res.push_back(s);
        }
        return res;
    }


    void execute(const std::vector<std::string>& args) override
    {
        std::vector<std::pair<std::string,std::string>> parsedargs = cmdlineparseiterationtwo(args);


        size_t rgsidx = SIZE_MAX;
        std::vector<std::string> rgparams {};

        std::string giname;
        if (parsedargs.size() > 0)
            if (parsedargs[0].first == "default" || parsedargs[0].first == "g")
                giname = parsedargs[0].second;
            else
            {
                std::cout << "Error: use -u along with a graph name\n";
                return;
            }
        else
        {
            std::cout << "Error: use -u along with a graph name\n";
            return;
        }

        bool found = false;
        size_t i;
        for (i = 0; !found && (i < _ws->items.size()); ++i)
        {
            found = found || _ws->items[i]->name == giname;

        }
        graphitem* gi;
        if (found)
        {
            if (gi = dynamic_cast<graphitem*>(_ws->items[--i]))
            {
                for (VERTEX_t j = 1; j < parsedargs.size(); ++j)
                {
                    found = false;
                    for (size_t k = 0; k < asois.size(); ++k)
                    {
                        if (parsedargs[j].first == asois[k]->shortname)
                        {
                            auto soi = (*asoifactory[k])(gi,parsedargs[j].second);
                            sois.push_back(soi);
                            soistypes.resize(sois.size());
                            soistypes[sois.size()-1] = k;
                            found = true;
                            break;
                        }
                    }
                    if (found)
                        continue;

                    if (parsedargs[j].first == "r")
                    {
                        auto parsedargs2 = cmdlineparseiterationthree(parsedargs[j].second);

                        for (size_t r = 0; r < parsedargs2.size(); ++r)
                        {
                            for (size_t l = 0; l < rgs.size(); ++l)
                            {
                                if (parsedargs2[r].first == rgs[l]->shortname())
                                {
                                    rgsidx = l;
                                    rgparams = parsedargs2[r].second;
                                    //for (int k = 0; k < rgparams.size(); ++k)
                                    //    std::cout << "rgparam " << rgparams[k] << ", ";
                                    //std::cout << "\n";
                                }
                            }
                        }
                    }
                }
                //
            } else
                std::cout << "Error dynamically casting to graphitem*\n";
        } else
        {
            std::cout << "Unknown graph item named " << giname << "\n";
            return;
        }
        if (rgsidx >= 0)
        {

            for (VERTEX_t i = 0; i < sois.size(); ++i) {
                rgs[rgsidx]->setparams(rgparams);
                int outof = stoi(rgparams[1]);

                // unsigned const thread_count = std::thread::hardware_concurrency();
                //unsigned const thread_count = 1;

                int cnt2 = 0;
                const double section = double(outof) / double(thread_count);
                std::vector<std::future<std::vector<workitems*>>> t;
                t.resize(thread_count);
                for (int m = 0; m < thread_count; ++m) {
                    const auto startidx = static_cast<size_t>(m * section);
                    const auto stopidx = static_cast<size_t>((m + 1.0) * section);

                    t[m] = std::async(&populatesubobjectfeature::threadrandomgraphs,this,
                        rgs[rgsidx],i, gi,stoi(rgparams[0]),
                        sois[i]->parentgi->g,&sois[i]->intvertices,stopidx-startidx);
                }
                for (int m = 0; m < thread_count; ++m)
                {
                    auto w = t[m].get();
                    for (auto r : w)
                    {
                        _ws->items.push_back(r);
                    }
                }
            }
        } else
        {
            for (size_t i = 0; i < sois.size(); ++i)
                _ws->items.push_back(sois[i]);
        }
        for (auto s : sois)
            delete s;
        sois.clear();
        soistypes.clear();
    }
};




#endif //FLAGCALC_FEATURE_U_H