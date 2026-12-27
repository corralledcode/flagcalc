//
// Created by peter on 2026-12-25.
//

#ifndef FLAGCALC_MEAS_GRAPHS_H
#define FLAGCALC_MEAS_GRAPHS_H


class Maxconnectedgmeas : public gmeas
{
};

class Closuregmeas : public gmeas
{
public:
    neighborstype* takemeas(neighborstype* ns, const params& ps ) override {
        int dim = ns->dim;
        auto gout = new graphtype(dim);
        copygraph(ns->g,gout);
        auto nsout = new neighborstype(gout);
        bool changed = true;
        while (changed)
        {
            changed = false;
            for (VERTEX_t i = 0; i < dim; ++i)
                for (VERTEX_t j = i+1; j < dim; ++j)
                    if (!gout->am->view.get_edge(i,j) && nsout->degrees[i] + nsout->degrees[j] >= dim)
                    {
                        gout->am->view.set_edge(i,j);
                        changed = true;
                    }
            if (changed)
                nsout->computeneighborslist();
        }
        return nsout;
    }

    neighborstype* takemeas(const WORKSPACEINDEX_t idx, const params& ps ) override {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

    Closuregmeas( mrecords* recin ) : gmeas(recin,"Closureg", "closure of the graph") {}
};


class Contractiongmeas : public gmeas
{
public:
    neighborstype* takemeas(neighborstype* ns, const params& ps ) override {
        auto gin = ns->g;
        auto U = ps[0].seti->getitrpos(false);
        std::vector<valms> vv {};
        for (VERTEX_t i = 0; i < gin->dim; ++i)
        {
            valms v;
            v.t = mtdiscrete;
            v.v.iv = i;
            vv.push_back(v);
        }
        valms vbase;
        bool found = false;
        while (!U.ended())
        {
            auto v = U.getnext();
            if (!found)
            {
                vbase = v;
                found = true;
            }
            if (v.t == mtstring)
            {
                for (auto n =0; n < gin->vertexlabels.size(); ++n)
                    if (gin->vertexlabels[n] == *v.v.rv)
                        vv[n].v.iv = -1; // marked for deletion

            } else
                vv[v.v.iv].v.iv = -1; // marked for deletion
        }
        // delete U;
        if (!found)
            return ns;
        std::vector<VERTEX_t> vv2 {};
        for (LONGINT i = vv.size()-1; i >= 0; --i)
            if (vv[i].v.iv == -1)
            {
                vv2.push_back(i);
                vv.erase(vv.begin() + i);
            }

        std::vector<VERTEX_t> vout;
        vv.push_back(vbase);
        VERTEX_t dim = vv.size();
        auto gout = new graphtype(dim);
        inducedsubgraphvertices(*gin,vv,vout,gout);
        inducedsubgraphedges(*gin,vout, gout);
        if (gin->vertexlabels.size() == gin->dim)
        {
            gout->vertexlabels.resize(dim);
            std::string conglomerate {};
            for (auto v : vv2)
                conglomerate = gin->vertexlabels[v] + conglomerate;
            gout->vertexlabels[dim - 1] = conglomerate;
        }

        vv.pop_back();
        for (auto u : vv2) {
            for (VERTEX_t i = 0; i < vv.size(); ++i)
                if (gin->am->view.get_edge(u,vv[i].v.iv))
                {
                    gout->am->view.set_edge(dim-1,i);
                    // gout->am[dim*(dim - 1) + i] = true;
                    // gout->am[dim*i + (dim - 1)] = true;
                }
        }

        auto nsout = new neighborstype(gout);
        return nsout;
    }

    neighborstype* takemeas(const WORKSPACEINDEX_t idx, const params& ps ) override {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

    Contractiongmeas( mrecords* recin ) : gmeas(recin,"Contractiong", "Contraction of the graph by given set of sets of vertices")
    {
        valms v;
        v.t = mtset;
        nps.push_back(std::pair{"U",v});
        bindnamedparams();
    }
};




class GraphonVEgmeas : public gmeas
{
public:
    neighborstype* takemeas(const WORKSPACEINDEX_t idx, const params& ps ) override
    {
        auto Upos = ps[0].seti->getitrpos(false);
        auto Fpos = ps[1].seti->getitrpos(false);
        VERTEX_t dim = Upos.getsize();
        auto gout = new graphtype(dim);
        VERTEX_t i = 0;
        gout->vertexlabels.resize(dim);
        auto vlabel = new std::string;
        while (!Upos.ended())
        {
            mtconverttostring(Upos.getnext(),vlabel);
            gout->vertexlabels[i++] = *vlabel;
        }
        memset(gout->am,false,dim*dim*sizeof(bool));
        delete vlabel;
        VERTEX_t v1, v2;
        auto vout1 = new std::string;
        auto vout2 = new std::string;
        while (!Fpos.ended())
        {
            auto pairitr = Fpos.getnext().seti->getitrpos(false);
            if (pairitr.getsize() != 2)
                std::cout << "Error non edge in set passed to GraphonVEg: set size is " << pairitr.getsize() << ", not 2\n";
            else
            {
                auto v1label = pairitr.getnext();
                auto v2label = pairitr.getnext();
                v1 = EMPTY_VERTEX;
                v2 = EMPTY_VERTEX;
                mtconverttostring(v1label,vout1);
                mtconverttostring(v2label,vout2);
                for (VERTEX_t i = 0; i < dim; ++i)
                {
                    if (gout->vertexlabels[i] == *vout1)
                    {
                        v1 = i;
                    } else
                        if (gout->vertexlabels[i] == *vout2)
                        {
                            v2 = i;
                        }
                }
                if (v1 != EMPTY_VERTEX && v1 < dim && v2 != EMPTY_VERTEX && v2 < dim)
                {
                    gout->am->view.set_edge(v1,v2);
                    // gout->am[v2*dim + v1] = true;
                }
            }
            // delete pairitr;
        }
        delete vout1;
        delete vout2;
        // delete Upos;
        // delete Fpos;
        neighborstype* out = new neighborstype(gout);
        return out;
    }
    GraphonVEgmeas( mrecords* recin ) : gmeas(recin,"GraphonVEg", "graph on given vertices and edges")
    {
        valms v1;
        valms v2;
        v1.t = mtset;
        v2.t = mtset;
        nps.emplace_back(std::pair{"U",v1});
        nps.emplace_back(std::pair{"F",v2});
        bindnamedparams();
    }
};



class SubgraphonUgmeas : public gmeas
{
public:
    neighborstype* takemeas(neighborstype* ns, const params& ps ) override
    {
        auto Upos = ps[0].seti->getitrpos(false);
        std::vector<valms> vv {};
        while (!Upos.ended())
            vv.push_back(Upos.getnext());
        auto g = ns->g;
        auto gout = new graphtype(vv.size());
        std::vector<VERTEX_t> vout;
        inducedsubgraphvertices(*g,vv,vout,gout);
        inducedsubgraphedges(*g,vout, gout);
        // delete Upos;
        return new neighborstype(gout);
    }
    neighborstype* takemeas(const WORKSPACEINDEX_t idx, const params& ps ) override
    {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    SubgraphonUgmeas( mrecords* recin ) : gmeas(recin,"SubgraphonUg", "Induced subgraph on given vertices")
    {
        valms v1;
        v1.t = mtset;
        nps.emplace_back(std::pair{"U",v1});
        bindnamedparams();
    }
};

class SubgraphonVEgmeas : public gmeas
{
public:
    neighborstype* takemeas(neighborstype* ns, const params& ps ) override
    {
        auto Vpos = ps[0].seti->getitrpos(false);
        auto Epos = ps[1].seti->getitrpos(false);
        std::vector<valms> vv {};
        while (!Vpos.ended())
            vv.push_back(Vpos.getnext());
        std::vector<std::pair<VERTEX_t,VERTEX_t>> ee {};
        while (!Epos.ended())
        {
            auto pairitr = Epos.getnext().seti->getitrpos(false);
            if (pairitr.getsize() != 2)
                std::cout << "Error non edge in set passed to SubgraphonVEg\n";
            else
            {
                ee.push_back({pairitr.getnext().v.iv, pairitr.getnext().v.iv});
            }
            // delete pairitr;
        }
        auto g = ns->g;
        auto gout = new graphtype(vv.size());
        std::vector<VERTEX_t> vout;
        subgraphvertices(*g,vv,vout,gout);
        subgraphedges(*g,vout,ee, gout);
        // delete Vpos;
        // delete Epos;
        return new neighborstype(gout);
    }
    neighborstype* takemeas(const WORKSPACEINDEX_t idx, const params& ps ) override
    {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    SubgraphonVEgmeas( mrecords* recin ) : gmeas(recin,"SubgraphonVEg", "Subgraph on given vertices and edges")
    {
        valms v1;
        v1.t = mtset;
        nps.emplace_back(std::pair{"H",v1});
        valms v2;
        v2.t = mtset;
        nps.emplace_back(std::pair{"F",v2});
        bindnamedparams();
    }
};


class Ggmeas : public gmeas
{
public:
    neighborstype* takemeas(neighborstype* ns, const params& ps ) override
    {
        std::vector<std::string> tempstrv {};
        tempstrv.push_back(*ps[0].v.rv);
        auto g = igraphstyle(tempstrv);
        auto out = new neighbors(g);
        return out;
    }
    neighborstype* takemeas(const WORKSPACEINDEX_t idx, const params& ps ) override
    {
        return takemeas(nullptr,ps);
    }
    Ggmeas( mrecords* recin ) : gmeas(recin,"Gg", "Graph on given string")
    {
        valms v1;
        v1.t = mtstring;
        nps.emplace_back(std::pair{"s",v1});
        bindnamedparams();
    }
};

class Kgmeas : public gmeas
{
public:
    neighborstype* takemeas(neighborstype* ns, const params& ps ) override
    {
        auto dim = ps[0].v.iv;
        auto g = new graphtype(dim);
        for (VERTEX_t i = 0; i < dim; ++i)
        {
            for (VERTEX_t j = i+1; j < dim; ++j)
            {
                g->am->view.set_edge(i,j);
            }
        }
        auto out = new neighbors(g);
        return out;
    }
    neighborstype* takemeas(const WORKSPACEINDEX_t idx, const params& ps ) override
    {
        return takemeas(nullptr,ps);
    }
    Kgmeas( mrecords* recin ) : gmeas(recin,"Kg", "Complete graph on n vertices")
    {
        valms v1;
        v1.t = mtdiscrete;
        nps.emplace_back(std::pair{"n",v1});
        bindnamedparams();
    }
};

class Igmeas : public gmeas
{
public:
    neighborstype* takemeas(neighborstype* ns, const params& ps ) override
    {
        auto dim = ps[0].v.iv;
        auto g = new graphtype(dim);
        memset(g->am,false,dim*dim*sizeof(bool));
        auto out = new neighbors(g);
        return out;
    }
    neighborstype* takemeas(const WORKSPACEINDEX_t idx, const params& ps ) override
    {
        return takemeas(nullptr,ps);
    }
    Igmeas( mrecords* recin ) : gmeas(recin,"Ig", "Independent graph on n vertices")
    {
        valms v1;
        v1.t = mtdiscrete;
        nps.emplace_back(std::pair{"n",v1});
        bindnamedparams();
    }
};

class Cgmeas : public gmeas
{
public:
    neighborstype* takemeas(neighborstype* ns, const params& ps ) override
    {
        auto dim = ps[0].v.iv;
        if (dim < 3)
        {
            std::cerr << "Cg: n must be at least 3" << std::endl;
            dim = 3;
        }
        auto g = new graphtype(dim);
        memset(g->am,false,dim*dim*sizeof(bool));
        for (VERTEX_t i = 0; i+1 < dim; ++i)
        {
            g->am->view.set_edge(i,i+1);
        }
        g->am->view.set_edge(dim-1,0);
        auto out = new neighbors(g);
        return out;
    }
    neighborstype* takemeas(const WORKSPACEINDEX_t idx, const params& ps ) override
    {
        return takemeas(nullptr,ps);
    }
    Cgmeas( mrecords* recin ) : gmeas(recin,"Cg", "Cyclic graph on n vertices")
    {
        valms v1;
        v1.t = mtdiscrete;
        nps.emplace_back(std::pair{"n",v1});
        bindnamedparams();
    }
};

class pPartitegmeas : public gmeas
{
public:
    neighborstype* takemeas(neighborstype* ns, const params& ps ) override
    {
        auto pitrpos = ps[0].seti->getitrpos(false);

        std::vector<std::vector<VERTEX_t>> vv {};

        VERTEX_t dim = 0;
        while (!pitrpos.ended())
        {
            auto psize = pitrpos.getnext().v.iv;
            std::vector<VERTEX_t> v(psize);
            std::iota(v.begin(), v.end(), dim);
            vv.push_back(v);
            dim += psize;
        }
        auto g = new graphtype(dim);
        memset(g->am,false,dim*dim*sizeof(bool));
        for (VERTEX_t i = 0; i < vv.size(); ++i)
            for (VERTEX_t j = i+1; j < vv.size(); ++j)
                for (auto v1 : vv[i])
                    for (auto v2 : vv[j])
                    {
                        g->am->view.set_edge(v1,v2);
                    }
        auto out = new neighborstype(g);
        // delete pitrpos;
        return out;
    }
    neighborstype* takemeas(const WORKSPACEINDEX_t idx, const params& ps ) override
    {
        return takemeas(nullptr,ps);
    }
    pPartitegmeas( mrecords* recin ) : gmeas(recin,"pPartiteg", "st(p)-partite graph on p[0],p[1],... vertices")
    {
        valms v1;
        v1.t = mttuple;
        nps.emplace_back(std::pair{"p",v1});
        bindnamedparams();
    }
};



class Complementgmeas : public gmeas
{
public:
    neighborstype* takemeas(neighborstype* ns, const params& ps ) override
    {
        auto gcomplement = graphcomplement(ns->g,ns);
        auto res = new neighborstype(gcomplement);
        return res;
    }
    neighborstype* takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        auto ns = (*rec->nsptrs)[idx];
        return this->takemeas(ns,ps);
    }
    Complementgmeas( mrecords* recin ) : gmeas(recin, "Complementg", "Complement of a graph") {}
};



#endif //FLAGCALC_MEAS_GRAPHS_H
