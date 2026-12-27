//
// Created by peter on 2026-12-25.
//

#include "types.h"
#include "../setitr/setitr_derived0.h"

valms to_mtbool( const valms v )
{
    valms res;
    res.t = mtbool;
    switch (v.t)
    {
    case mtbool:
        {
            res.v.bv = v.v.bv;
            break;
        }
    case mtdiscrete:
        {
            res.v.bv = (bool)v.v.iv;
            break;
        }
    case mtcontinuous:
        {
            res.v.bv = (bool)v.v.dv;
            break;
        }
    default:
        std::cout << "Not yet implemented to_mtbool type\n";
        res.v.bv = false;
        break;
    }
    return res;
}

valms to_mtdiscrete( const valms v )
{
    valms res;
    res.t = mtdiscrete;
    switch (v.t)
    {
    case mtbool:
        res.v.iv = v.v.bv ? 1 : 0;
        break;
    case mtdiscrete:
        res.v.iv = v.v.iv;
        break;
    case mtcontinuous:
        res.v.iv = v.v.dv;
        break;
    default:
        std::cout << "Not yet implemented to_mtdiscrete type\n";
        break;
    }
    return res;
}

valms to_mtcontinuous( const valms v )
{
    valms res;
    res.t = mtcontinuous;
    switch (v.t)
    {
    case mtbool:
        res.v.dv = v.v.bv;
        break;
    case mtdiscrete:
        res.v.dv = v.v.iv;
        break;
    case mtcontinuous:
        res.v.dv = v.v.dv;
        break;
    default:
        std::cout << "Not yet implemented to_mtcontinuous type\n";
        break;
    }
    return res;
}


void mtconvertboolto( const bool vin, valms& vout )
{
    switch (vout.t)
    {
        case mtbool: vout.v.bv = vin;
            break;
        case mtdiscrete: vout.v.iv = vin ? 1 : 0;
            break;
        case mtcontinuous: vout.v.dv = vin ? 1 : 0;
            break;
    case mtset: vout.seti = std::make_unique<setitrint>(vin ? 1 : 0);
            break;
    case mttuple: vout.seti = std::make_unique<setitrint>(vin ? 1 : 0);
            break;
        case mtstring: vout.v.rv = new std::string(vin ? "true" : "false");
            break;
        case mtgraph: {
            auto g = new graphtype(vin ? 1 : 0);
            zerograph(g);
            vout.v.nsv = new neighborstype(g);
            break;
        }
        case mtuncast: {
            valms v;
            v.t = mtbool;
            v.v.bv = vin;
            vout.t = mtbool;
            mtconverttobool(v,vout.v.bv);
            break;
        }
    }
}
void mtconvertdiscreteto( const LONGINT vin, valms& vout )
{
    switch (vout.t)
    {
    case mtbool: vout.v.bv = vin != 0 ? true : false;
        break;
    case mtdiscrete: vout.v.iv = vin;
        break;
    case mtcontinuous: vout.v.dv = vin != 0 ? 1 : 0;
        break;
    case mtset: vout.seti = std::make_unique<setitrint>(vin);
        break;
    case mttuple: vout.seti = std::make_unique<setitrint>(vin);
        break;
    case mtstring: vout.v.rv = new std::string(std::to_string(vin));
        break;
    case mtgraph: {
        auto g = new graphtype(vin);
        zerograph(g);
        vout.v.nsv = new neighborstype(g);
        break;
        }
    case mtuncast: {
        valms v;
        v.t = mtdiscrete;
        v.v.iv = vin;
        vout.t = mtdiscrete;
        mtconverttodiscrete(v,vout.v.iv);
        break;
    }
    }
}
void mtconvertcontinuousto( const double vin, valms& vout )
{
    switch (vout.t)
    {
    case mtbool: vout.v.bv = abs(vin) >= ABSCUTOFF ? true : false;
        break;
    case mtdiscrete: vout.v.iv = (int)vin;
        break;
    case mtcontinuous: vout.v.dv = vin;
        break;
    case mtset: vout.seti = std::make_unique<setitrint>((int)vin );
        break;
    case mttuple: vout.seti = std::make_unique<setitrint>((int)vin );
        break;
    case mtstring: vout.v.rv = new std::string(std::to_string(vin));
        break;
    case mtgraph: {
        auto g = new graphtype((int)vin);
        zerograph(g);
        vout.v.nsv = new neighborstype(g);
        break;
    }
    case mtuncast: {
        valms v;
        v.t = mtcontinuous;
        v.v.dv = vin;
        vout.t = mtcontinuous;
        mtconverttocontinuous(v,vout.v.dv);
        break;
    }
    }
}
void mtconvertsetto( const std::unique_ptr<setitr>& vin, valms& vout )
{
    switch (vout.t) {
    case mtbool: vout.v.bv = vin->getsize() > 0 ? true : false;
        break;
    case mtdiscrete: vout.v.iv = vin->getsize();
        break;
    case mtcontinuous: vout.v.dv = vin->getsize();
        break;
    case mtset:
    case mttuple: vout.seti = vin ? vin->clone() : nullptr;
        break;
    case mtstring: vout.v.rv = new std::string("{ SET of size " + std::to_string(vin->getsize()) + "}");
        break;
    case mtgraph:
        {
            /* First count how many vertices */

            auto pos = vin->getitrpos(false);
            pos.reset();

            std::vector<valms> tempvertices {};
            std::vector<VERTEX_t> tempedges {};
            while (!pos.ended())
            {
                const auto& edge = pos.getnext();
                edge.seti->reset();
                auto v1 = edge.seti->getnext();
                auto v2 = edge.seti->getnext();
                tempvertices.push_back(std::move(v1));
                tempvertices.push_back(std::move(v2));

                /*                auto edge = pos.getnext();
                                edge.seti->reset();
                                auto v1 = edge.seti->getnext();
                                auto v2 = edge.seti->getnext();
                                tempvertices.push_back(v1);
                                tempvertices.push_back(v2);*/
                tempedges.push_back(tempvertices.size()-1);
                tempedges.push_back(tempvertices.size()-2);

                std::vector<valms> vertices {};
                std::vector<VERTEX_t> vertexindices {};
                vertexindices.resize(tempvertices.size());
                for (VERTEX_t i = 0; i < tempvertices.size(); ++i)
                {
                    bool found = false;
                    int j;
                    for (j = 0; !found && j < vertices.size(); ++j)
                        found = mtareequal(tempvertices[i], vertices[j]);
                    if (!found)
                    {
                        vertices.push_back(tempvertices[i]);
                        vertexindices[i] = vertices.size()-1;
                    } else
                    {
                        vertexindices[i] = j-1;
                    }
                    if (!found)
                    {
                        vertices.push_back(std::move(tempvertices[i]));
                        vertexindices[i] = vertices.size() - 1;
                    } else
                    {
                        vertexindices[i] = j - 1;
                    }

                }

                // delete pos;

                VERTEX_t dim = vertices.size();
                auto g = new graphtype(dim);
                for (VERTEX_t i = 0; i < vertexindices.size(); ++i)
                    for (VERTEX_t j = i+1; j < vertexindices.size(); ++j) {
                        if (tempedges[i] == j || tempedges[j] == i)
                        {
                            g->am->view.set_edge(vertexindices[i],vertexindices[j]);
                        }
                    }
                vout.v.nsv = new neighbors(g);
                break;
            }
        }
        case mtuncast: {
            valms v;
            v.t = mtset;
            v.seti = vin ? vin->clone() : nullptr;
            vout.t = mtset;
            mtconverttoset(v,vout.seti);
            break;
        }
    }
}
void mtconverttupleto( const std::unique_ptr<setitr>& vin, valms& vout )
{
    switch (vout.t)
    {
    case mtbool: vout.v.bv = vin->getsize() > 0 ? true : false;
        break;
    case mtdiscrete: vout.v.iv = vin->getsize();
        break;
    case mtcontinuous: vout.v.dv = vin->getsize();
        break;
    case mtset:
    case mttuple: vout.seti = vin ? vin->clone() : nullptr;
        break;
    case mtstring: vout.v.rv = new std::string("< TUPLE of size " + std::to_string(vin->getsize()) + ">");
        break;
    case mtgraph: {
        auto g = new graphtype(vin->getsize());
        zerograph(g);
        vout.v.nsv = new neighborstype(g);
        break;
    }
    case mtuncast: {
        // valms v;
        // v.t = mttuple;
        // v.seti = vin ? vin->clone() : nullptr;
        // vout.t = mttuple;
        // mtconverttotuple(v,vout.seti);
        // break;
    }
    }
}
void mtconvertstringto( std::string* vin, valms& vout )
{
    switch (vout.t)
    {
    case mtbool: vout.v.bv = stoi(*vin) != 0 ? true : false;
        break;
    case mtdiscrete: vout.v.iv = stoi(*vin);
        break;
    case mtcontinuous: vout.v.dv = stod(*vin);
        break;
    case mtset:
    case mttuple: {
        const std::regex r2 {"([[:alpha:]]\\w*)"};
        std::vector<valms> out2 {};
        for (std::sregex_iterator p2(vin->begin(), vin->end(), r2); p2 != std::sregex_iterator{}; ++p2)
        {
            valms v;
            v.t = mtstring;
            v.v.rv = new std::string((*p2)[1].str()); // Constructs directly from the submatch string
            out2.push_back(std::move(v));
        }
        vout.seti = std::make_unique<setitr>(std::move(out2));
        break;
    }
    case mtstring:
        {
            vout.v.rv = vin;
            break;
        }
    case mtgraph:
        {
            std::vector<std::string> temp {};
            temp.push_back(*vin);
            auto g = igraphstyle(temp);
            vout.v.nsv = new neighbors(g);
            break;
        }
    }
}
void mtconvertgraphto( neighborstype* vin, valms& vout )
{
    switch (vout.t)
    {
    case mtbool: vout.v.dv = vin->g->dim > 0 ? true : false;
        break;
    case mtdiscrete: vout.v.iv = vin->g->dim;
        break;
    case mtcontinuous: vout.v.dv = vin->g->dim;
        break;
    case mtset:
    case mttuple:
        {
            std::vector<valms> out2 {};
            int dim = vin->g->dim;
            if (vin->g->vertexlabels.size() == dim)
                for (VERTEX_t i = 0; i < dim; ++i)
                {
                    valms v;
                    v.t = mtstring;
                    v.v.rv = new std::string(vin->g->vertexlabels[i]);
                    out2.push_back(v);
                }
                else
                for (VERTEX_t i = 0; i < dim; ++i)
                {
                    valms v;
                    v.t = mtstring;
                    v.v.rv = new std::string(std::to_string(i));
                    out2.push_back(v);
                }
            vout.seti = std::make_unique<setitr>(out2);
            break;
        }
    case mtstring: {
        std::stringstream ss {};
        osmachinereadablegraph(ss,vin->g);
        vout.v.rv = new std::string(ss.str());
        break;
    }
    case mtgraph: vout.v.nsv = vin;
        break;
    }
}
void mtconverttobool( const valms& vin, bool& vout )
{
    switch (vin.t)
    {
    case mtbool: vout = vin.v.bv; break;
    case mtdiscrete: vout = vin.v.iv != 0 ? true : false; break;
    case mtcontinuous: vout = abs(vin.v.dv) >= ABSCUTOFF ? true : false; break;
    case mtset:
    case mttuple: vout = vin.seti->getsize() > 0 ? true : false; break;
    case mtstring: vout = stoi(*vin.v.rv) != 0 ? true : false; break;
    case mtgraph: vout = vin.v.nsv->g->dim > 0 ? true : false; break;
    case mtuncast: mtconverttobool(*vin.uv,vout); break;
    }
}
void mtconverttodiscrete( const valms& vin, LONGINT& vout )
{
    switch (vin.t)
    {
    case mtbool: vout = (int)vin.v.bv; break;
    case mtdiscrete: vout = vin.v.iv; break;
    case mtcontinuous: vout = (int)vin.v.dv; break;
    case mtset:
    case mttuple: vout = vin.seti->getsize(); break;
    case mtstring: vout = stoi(*vin.v.rv); break;
    case mtgraph: vout = vin.v.nsv->g->dim; break;
    case mtuncast: mtconverttodiscrete(*vin.uv,vout); break;
    }
}
void mtconverttocontinuous( const valms& vin, double& vout )
{
    switch (vin.t)
    {
    case mtbool: vout = vin.v.bv ? 1 : 0; break;
    case mtdiscrete: vout = vin.v.iv; break;
    case mtcontinuous: vout = vin.v.dv; break;
    case mtset:
    case mttuple: vout = vin.seti->getsize(); break;
    case mtstring: vout = stod(*vin.v.rv); break;
    case mtgraph: vout = vin.v.nsv->g->dim; break;
    case mtuncast: mtconverttocontinuous(*vin.uv,vout); break;
    }
}
void mtroundtodiscrete( const valms& vin, LONGINT& vout )
{
    switch (vin.t)
    {
    case mtbool: vout = (int)vin.v.bv; break;
    case mtdiscrete: vout = vin.v.iv; break;
    case mtcontinuous: vout = std::round(vin.v.dv); break;
    case mtset:
    case mttuple: vout = vin.seti->getsize(); break;
    case mtstring: vout = stoi(*vin.v.rv); break;
    case mtgraph: vout = vin.v.nsv->g->dim; break;
    case mtuncast: mtconverttodiscrete(*vin.uv,vout); break;
    }
}

void mtconverttoset( valms& vin, std::unique_ptr<setitr>& vout )
{
    switch (vin.t) {
        case mtbool: {vout = std::make_unique<setitrint>(vin.v.bv ? 1 : 0); break;}
        case mtdiscrete: {
            vout = std::make_unique<setitrint>(vin.v.iv); break; // verify works with any negative not just -1
        }
        case mtcontinuous: {vout = std::make_unique<setitrint>((int)vin.v.dv); break;}
        case mtset:
        case mttuple: vout = vin.seti ? vin.seti->clone() : nullptr;
            // vin.seti = nullptr;
            break;

        case mtstring:
        {
            const std::regex r2 {"([[:alpha:]]\\w*)"};
            std::vector<valms> out2 {};
            for (std::sregex_iterator p2(vin.v.rv->begin(),vin.v.rv->end(),r2); p2!=std::sregex_iterator{}; ++p2)
            {
                valms v {};
                v.t = mtstring;
                v.v.rv = new std::string((*p2)[1]);
                out2.push_back(v);
            }
            vout = std::make_unique<setitr>(out2);
            break;
        }
        case mtgraph:
        {
            vout = std::make_unique<setitrint>(vin.v.nsv->g->dim); break;
            break;
        }
        case mtuncast:
        {
            mtconverttoset(*vin.uv,vout);
            break;
        }
    }
}



setitr* mtconverttoset_view( valms& vin, std::unique_ptr<setitr>& scratch )
{
    switch (vin.t) {
    case mtbool: {scratch = std::make_unique<setitrint>(vin.v.bv ? 1 : 0); return scratch.get();}
    case mtdiscrete: {
        scratch = std::make_unique<setitrint>(vin.v.iv); break; // verify works with any negative not just -1
        return scratch.get();
    }
    case mtcontinuous: {scratch = std::make_unique<setitrint>((int)vin.v.dv); return scratch.get();}
    case mtset:
    case mttuple: return vin.seti.get();
        // vin.seti = nullptr;
        break;
    }
    return nullptr;
}


std::unique_ptr<setitr> mtconverttoset_own(valms&& vin)
{
    switch (vin.t) {
    case mtbool:       return std::make_unique<setitrint>(vin.v.bv ? 1 : 0);
    case mtdiscrete:   return std::make_unique<setitrint>(vin.v.iv);
    case mtcontinuous: return std::make_unique<setitrint>(static_cast<int>(vin.v.dv));
    case mtset:
    case mttuple:      return std::move(vin.seti); // ZERO-COPY ownership transfer!
    // case mtstring:     // ...
    }
    return nullptr;
}



void mtconverttotuple( const valms& vin, std::unique_ptr<setitr>& vout )
{
    switch (vin.t)
    {
    case mtbool: {vout = std::make_unique<setitrint>(vin.v.bv ? 1:0); break;}
    case mtdiscrete: {vout = std::make_unique<setitrint>(vin.v.iv); break;}
    case mtcontinuous: {vout = std::make_unique<setitrint>(vin.v.dv); break;}
    case mtset:
    case mttuple: {vout = vin.seti ? vin.seti->clone() : nullptr; break;}
    case mtstring:
        {
            const std::regex r2 {"([[:alpha:]]\\w*)"};
            std::vector<valms> out2 {};
            for (std::sregex_iterator p2(vin.v.rv->begin(),vin.v.rv->end(),r2); p2!=std::sregex_iterator{}; ++p2)
            {
                valms v {};
                v.t = mtstring;
                v.v.rv = new std::string((*p2)[1]);
                out2.push_back(v);
            }
            vout = std::make_unique<setitr>(out2);
            break;
        }
    case mtgraph:
        {
            vout = std::make_unique<setitrint>(vin.v.nsv->g->dim); break;
        }
    case mtuncast:
        {
            mtconverttotuple(*vin.uv,vout);
            break;
        }
    }
}
void mtconverttostring( const valms& vin, std::string*& vout )
{
    switch (vin.t) {
        case mtbool: *vout = vin.v.bv ? "true" : "false" ; break;
        case mtdiscrete: *vout = std::to_string(vin.v.iv); break;
        case mtcontinuous: *vout = std::to_string(vin.v.dv); break;
        case mtset:
            {
                vout->clear();
                vout = new std::string;
                *vout = "{";
                auto itr = vin.seti->getitrpos(false);
                std::string* s = new std::string;
                auto first = true;
                while (!itr.ended())
                {
                    if (!first)
                    {
                        *vout = *vout + ",";
                    } else
                        first = false;
                    const valms v = itr.getnext();
                    mtconverttostring(v,s);
                    *vout = *vout + *s;
                }
                *vout = *vout + "}";
                delete s;
                // delete itr;
                break;
            }
        //*vout = "{ SET of size " + std::to_string(vin.seti->getsize()) + "}"; break;
        case mttuple:
            {
                vout->clear();
                vout = new std::string;
                *vout = "<";
                auto itr = vin.seti->getitrpos(false);
                std::string* s = new std::string;
                auto first = true;
                while (!itr.ended())
                {
                    if (!first)
                    {
                        *vout = *vout + ",";
                    } else
                        first = false;
                    const valms v = itr.getnext();
                    mtconverttostring(v,s);
                    *vout = *vout + *s;
                }
                *vout = *vout + ">";
                delete s;
                // delete itr;
                break;
            }
            // *vout = "< TUPLE of size " + std::to_string(vin.seti->getsize()) + ">"; break;
        case mtstring: *vout = *vin.v.rv; break;
        case mtgraph: {
            std::stringstream ss {};
            osmachinereadablegraph(ss,vin.v.nsv->g);
            *vout = ss.str();
            break;
        }
        case mtuncast:
        {
            mtconverttostring(*vin.uv,vout);
            break;
        }
    }

}
void mtconverttograph( const valms& vin, neighborstype*& vout )
{
    switch (vin.t) {
        case mtbool: {vout = new neighborstype(new graphtype(vin.v.bv ? 1 : 0)); break;}
        case mtdiscrete: {vout = new neighborstype(new graphtype(vin.v.iv)); break;}
        case mtcontinuous: {vout = new neighborstype(new graphtype((int)vin.v.dv)); break;}
        case mtset:
        case mttuple:
        {
            /* First count how many vertices */

            auto pos = vin.seti->getitrpos(false);
            pos.reset();

            std::vector<valms> tempvertices {};
            std::vector<VERTEX_t> tempedges {};
            while (!pos.ended())
            {
                auto edge = pos.getnext();
                edge.seti->reset();
                auto v1 = edge.seti->getnext();
                auto v2 = edge.seti->getnext();
                tempvertices.push_back(v1);
                tempvertices.push_back(v2);
                tempedges.push_back(tempvertices.size()-1);
                tempedges.push_back(tempvertices.size()-2);
            }
            std::vector<valms> vertices {};
            std::vector<VERTEX_t> vertexindices {};
            vertexindices.resize(tempvertices.size());
            for (VERTEX_t i = 0; i < tempvertices.size(); ++i)
            {
                bool found = false;
                int j;
                for (j = 0; !found && j < vertices.size(); ++j)
                    found = mtareequal(tempvertices[i], vertices[j]);
                if (!found)
                {
                    vertices.push_back(tempvertices[i]);
                    vertexindices[i] = vertices.size()-1;
                } else
                {
                    vertexindices[i] = j-1;
                }
            }

            // delete pos;

            int dim = vertices.size();
            auto g = new graphtype(dim);
            memset(g->am,false,dim*dim*sizeof(bool));
            for (VERTEX_t i = 0; i < vertexindices.size(); ++i)
                for (VERTEX_t j = i+1; j < vertexindices.size(); ++j) {
                    if (tempedges[i] == j || tempedges[j] == i)
                    {
                        g->am->view.set_edge(vertexindices[i],vertexindices[j]);
                    }
                }
            vout = new neighborstype(g);
            break;
        }
        case mtstring:
        {
            std::vector<std::string> temp {};
            temp.push_back(*vin.v.rv);
            auto g = igraphstyle(temp);
            vout = new neighbors(g);
            break;
        }
        case mtgraph: vout = vin.v.nsv;
            break;
        case mtuncast:
        {
            mtconverttograph(*vin.uv,vout);
            break;
        }
    }

}
void mtconverttype1( const valms& vin, valms& vout )
{
    switch (vin.t)
    {
        case measuretype::mtbool: mtconvertboolto(vin.v.bv,vout); break;
        case measuretype::mtdiscrete: mtconvertdiscreteto(vin.v.iv,vout); break;
        case measuretype::mtcontinuous: mtconvertcontinuousto(vin.v.dv,vout); break;
        case measuretype::mtset: mtconvertsetto(vin.seti,vout); break;
        case measuretype::mttuple: mtconverttupleto(vin.seti,vout); break;
        case measuretype::mtstring: mtconvertstringto(vin.v.rv,vout); break;
        case measuretype::mtgraph: mtconvertgraphto(vin.v.nsv,vout); break;
        case measuretype::mtuncast: mtconverttype1(*vin.uv,vout); break;
    }

}
void mtconverttype2( valms& vin, valms& vout )
{
    switch (vout.t)
    {
    case measuretype::mtbool: mtconverttobool(vin,vout.v.bv); break;
    case measuretype::mtdiscrete: mtconverttodiscrete(vin,vout.v.iv); break;
    case measuretype::mtcontinuous: mtconverttocontinuous(vin,vout.v.dv); break;
    case measuretype::mtset: mtconverttoset( vin, vout.seti); break;
    case measuretype::mttuple: mtconverttotuple(vin,vout.seti); break;
    case measuretype::mtstring: mtconverttostring(vin,vout.v.rv); break;
    case measuretype::mtgraph: mtconverttograph(vin,vout.v.nsv); break;
    case measuretype::mtuncast: mtconverttype2(*vin.uv,vout); break;
    }
}
bool graphsequal( graphtype* g1, graphtype* g2 ) {
// obviously a question of using heavier machinery, as in using graph isomorphisms here...
// also note the code assumes the adjacency matrices are properly formed
    int dim = g1->dim;
    if (dim != g2->dim) return false;
    for (VERTEX_t i = 0; i+1 < dim; ++i)
        for (VERTEX_t j = i+1; j < dim; ++j)
            if (g1->am->view.get_edge(i,j) != g2->am->view.get_edge(i,j))
                return false;
    return true;
}
bool mtareequal( const valms& v, const valms& w ) { // initially overloaded the == ops, but this seems more kosher
    if (v.t == mtuncast || w.t == mtuncast) {
        if (v.t == mtuncast || w.t == mtuncast) {
            const valms* vp = &v;
            const valms* wp = &w;
            while (vp->t == mtuncast)
                vp = vp->uv;
            while (wp->t == mtuncast)
                wp = wp->uv;
            return mtareequal(*vp, *wp);
        }
        // auto vbase = v;
        // auto wbase = w;
        // while (vbase.t == mtuncast)
            // vbase = *vbase.uv;
        // while (wbase.t == mtuncast)
            // wbase = *wbase.uv;
        // return mtareequal(vbase,wbase);
    }

    if (v.t != w.t)
        return false;
    switch (v.t) {
        case mtbool:
        case mtdiscrete:
            return v == w;
        case mtcontinuous:
            return abs(v.v.dv - w.v.dv) < ABSCUTOFF;
        case mtset: {
            auto abstractsetops = getsetops( v.seti.get(), w.seti.get() );
            bool res = abstractsetops->boolsetops( formulaoperator::foe );
            // delete abstractsetops;
            return res; }
        case mttuple: {
            auto abstracttupleops = gettupleops( v.seti.get(), w.seti.get() );
            bool res = abstracttupleops->boolsetops( formulaoperator::foe );
            // delete abstracttupleops;
            return res; }
        case mtstring:
            return *v.v.rv == *w.v.rv;
        case mtgraph:
            return graphsequal( v.v.nsv->g, w.v.nsv->g );
        default: std::cout << "Unsupported type " << v.t << " in mtareequal\n";
        return false;
    }
}

bool mtareequalgenerous( const valms& v, valms& w ) { // initially overloaded the == ops, but this seems more kosher
    if (v.t == mtuncast || w.t == mtuncast) {
        auto vbase = v;
        auto wbase = w;
        while (vbase.t == mtuncast)
            vbase = *vbase.uv;
        while (wbase.t == mtuncast)
            wbase = *wbase.uv;
        return mtareequalgenerous(vbase,wbase);
    }
    // if (v.t != w.t)
    //    return false;

    switch (v.t) {
    case mtbool:
        {
            switch (w.t)
            {
                case mtbool: return v.v.bv == w.v.bv;
                case mtdiscrete: return (v.v.bv && w.v.iv != 0) || (!v.v.bv && w.v.iv == 0);
                case mtcontinuous: return v.v.bv && w.v.dv != 0.0;
            }
            return false;
        }
    case mtdiscrete:
        {
            switch (w.t)
            {
                case mtbool: return (w.v.bv && v.v.iv != 0) || (!w.v.bv && v.v.iv == 0);
                case mtdiscrete: return v.v.iv == w.v.iv;
                case mtcontinuous: return (double)v.v.iv == w.v.dv;
            }
            return false;
        }
    case mtcontinuous:
        {
            switch (w.t)
            {
                case mtbool: return (w.v.bv && v.v.dv != 0.0) || (!w.v.bv && v.v.dv == 0.0);
                case mtdiscrete: return (double)v.v.iv == w.v.dv;
                case mtcontinuous: return v.v.dv == w.v.dv;
            }
            return false;
        }
    case mtset: {
            std::unique_ptr<setitr> scratch{};
            // mtconverttoset(w,scratch);
            const setitr* w_ptr = mtconverttoset_view(w, scratch);
            // mtconverttoset(w, scratch);
            // auto abstractsetops = getsetops( v.seti.get(), w.seti.get() );
            auto abstractsetops = getsetops( v.seti.get(), w_ptr );
            bool res = abstractsetops->boolsetops( formulaoperator::foe );
            // delete abstractsetops;
            return res; }
    case mttuple: {
            std::unique_ptr<setitr> temp;
            mtconverttotuple(w,temp);
            auto abstracttupleops = gettupleops( v.seti.get(), temp.get() );
            bool res = abstracttupleops->boolsetops( formulaoperator::foe );
            // delete abstracttupleops;
            return res; }
    case mtstring:
        if (w.t == mtstring)
            return *v.v.rv == *w.v.rv;
        return false;
    case mtgraph:
        if (w.t == mtgraph)
            return graphsequal( v.v.nsv->g, w.v.nsv->g );
        return false;
    }
    // for now, in view of need to compare non-equal types beyond those cast above, don't return this error msg
    // (that is, need to check two disparate sets, like V and E, for shared elements)
    std::cerr << "Unsupported type " << v.t << " and " << w.t << " in mtareequalgenerous\n";
    return false;
}
