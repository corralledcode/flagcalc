//
// Created by peterglenn on 6/6/24.
//

// Use caution: one out of three must be asserted to be #defined:
// The working thread for 1 is THREADED1 (not THREADPOOL1) but slower
//#define THREADPOOL1
//#define THREADED1

#define NOTTHREADED1

// Use caution: one out of three must be asserted to be #defined:
// The THREADED2 functionality is now working, in some cases faster and in some slower
//#define THREADPOOL2
#define THREADED2
#include "graphs.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <variant>

#include "types.h"

#ifdef MSVC
#include <execution>
#include <algorithm>
#else
#include <execution>
// #include <pstl/execution_defs.h>
#endif
//#define NOTTHREADED2

#ifdef THREADED1
#define THREADED
#endif
#ifdef THREADED2
#define THREADED
#endif
#ifdef THREADPOOL1
#define THREADPOOL
#endif
#ifdef THREADPOOL2
#define THREADPOOL
#endif
#ifdef NOTTHREADED1
#define NOTTHREADED
#endif
#ifdef NOTTHREADED2
#define NOTTHREADED
#endif

// Choose one of the two following; they affect the FPs sorting in the code below "sortneighbors"
//#define QUICKSORT2
#define NAIVESORT2


// #include "config.h"
// #include "graphs.h"

#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <functional>
#include <future>
#include <iostream>
#include <ranges>
#include <vector>
#include <string>
#include <sstream>
#include <cstddef>
#include <cstdint>



#include "../mathfn.h"
#ifdef THREADPOOL
#include "thread_pool.cpp"
#endif
#ifdef THREADED
#include <thread>
#endif

#define MAXFACTORIAL 0

bool neighbors::computeneighborslist()
{
#ifdef CUDAFORCOMPUTENEIGHBORSLIST
    CUDAcomputeneighborslistwrapper(g, this);
#else
    CPUcomputeneighborslist();
#endif
    return true;
}
bool neighbors::CPUcomputeneighborslist() {
    maxdegree = EMPTY_VERTEX;
    free(neighborslist);
    free(nonneighborslist);
    free(degrees);
    neighborslist = (VERTEX_t*)calloc(dim * dim, sizeof(VERTEX_t));
    nonneighborslist = (VERTEX_t*)calloc(dim * dim, sizeof(VERTEX_t));
    degrees = (VERTEX_t*)calloc(dim,sizeof(VERTEX_t) );
    auto nondegrees = new VERTEX_t[dim];
    for (VERTEX_t n = 0; n < dim; ++n) {
        degrees[n] = 0;
        for (VERTEX_t i = 0; i < dim; ++i) {
            if (g->am->view.get_edge(n,i)) {
                neighborslist[n * dim + degrees[n]] = i;
                degrees[n]++;
            }
        }
        maxdegree = maxdegree == EMPTY_VERTEX || degrees[n] > maxdegree ? degrees[n] : maxdegree ;
    }
    for (VERTEX_t n = 0; n < dim; ++n) {
        nondegrees[n] = 0;
        for (VERTEX_t i = 0; i < dim; ++i) {
            if (n != i && !g->am->view.get_edge(n,i)) {
                nonneighborslist[n*dim + nondegrees[n]] = i;
                nondegrees[n]++;
            }
        }
    }
#ifndef NDEBUG
#ifdef SIMPLEGRAPHS
#ifndef NDEBUG
    // also debatable, as it slows things down quite a lot
    for (VERTEX_t n = 0; n < dim; ++n) {
        if (degrees[n] + nondegrees[n] != dim-1) {
            std::cout << "BUG in computeneighborslist: degrees[" << n << "] + nondegrees[" << n << "] == "
            << degrees[n] << " + " << nondegrees[n] << " == " << degrees[n] + nondegrees[n] << " != dim-1\n";
            osadjacencymatrix( std::cout, g);
            return false;
        }
    }
#endif

#endif
#endif

    delete nondegrees;

    return true;
}

std::int8_t cmpwalk( const neighbors& ns, const FP& w1, const FP& w2 ) { // return -1 if w1 > w2; 0 if w1 == w2; 1 if w1 < w2
    std::int8_t res = -1;
    if (w1.parent == nullptr) {
        if (w2.parent == nullptr) {
            res = 0;
        } else {
            return cmpwalk( ns, w1, *w2.parent);
        }
    }
    if (w2.parent == nullptr) {
        return cmpwalk( ns, *w1.parent, w2 );
    }

    if (res != 0)
        res = cmpwalk( ns, *w1.parent, *w2.parent);

    if (res == 0) {
        if (ns.degrees[w1.v] > ns.degrees[w2.v]) {
            return -1;
        } else {
            if (ns.degrees[w1.v] == ns.degrees[w2.v]) {
                return 0;
            } else {
                return 1;
            }
        }
    }
    return res;
}


int FPcmp( const neighbors* ns1, const neighbors* ns2, const FP* w1, const FP* w2 ) { // acts without consideration of self or parents; looks only downwards

    if (ns1->g->dim != ns2->g->dim)
        return ns1->g->dim < ns2->g->dim ? 1 : -1;

    int multiplier = (w1->invert ? -1 : 1);
    //multiplier = 1;
    if (w1->invert != w2->invert)
        return multiplier;

    if (w1->nscnt > w2->nscnt) {
        return (-1)*multiplier;
    } else {
        if (w1->nscnt < w2->nscnt) {
            return multiplier;
        }
    }


    for (VERTEX_t n = 0; n < w1->nscnt; ++n) {
        if (w1->ns[n].invert != w2->ns[n].invert) {
            return (w1->ns[n].invert ? -1 : 1);
        }
        if (ns1->degrees[w1->ns[n].v] < ns2->degrees[w2->ns[n].v]) {
            return 1;
        } else {
            if (ns1->degrees[w1->ns[n].v] > ns2->degrees[w2->ns[n].v]) {
                return (-1);
            }
        }
    }

    VERTEX_t n = 0;
    int res = 0;
    while ((res == 0) && (n < w1->nscnt)) {
        res = FPcmp(ns1,ns2,&w1->ns[n],&w2->ns[n]);
        n++;
    }
    return res * multiplier;
}


int FPcmpextends( const VERTEX_t* m1, const VERTEX_t* m2, const neighbors* ns1, const neighbors* ns2, const FP* w1, const FP* w2 ) { // acts without consideration of self or parents; looks only downwards

    if (ns1->g->dim != ns2->g->dim)
        return ns1->g->dim < ns2->g->dim ? 1 : -1;

    int multiplier = (w1->invert ? -1 : 1);
    //multiplier = 1;
    if (w1->invert != w2->invert)
        return multiplier;

    if (w1->nscnt > w2->nscnt) {
        return (-1)*multiplier;
    } else {
        if (w1->nscnt < w2->nscnt) {
            return multiplier;
        }
    }


    for (VERTEX_t n = 0; n < w1->nscnt && n < w2->nscnt; ++n) {
        if (w1->ns[n].invert != w2->ns[n].invert) {
            return (w1->ns[n].invert ? -1 : 1);
        }
        if (ns1->degrees[w1->ns[n].v] < ns2->degrees[w2->ns[n].v]) {
            return 1;
        } else {
            if (ns1->degrees[w1->ns[n].v] > ns2->degrees[w2->ns[n].v]) {
                return -1;
            }
        }
    }


    VERTEX_t n = 0;
    int res = 0;

    while (res == 0 && n < w1->nscnt) {
        res = FPcmpextends(m1,m2,ns1,ns2,&w1->ns[n],&w2->ns[n]);

        if (res == 0) {
            if (m1[w1->ns[n].v] != 0)
                if (m1[w1->ns[n].v] != (w2->ns[n].v +1) )
                    res = -1;
            if (m2[w2->ns[n].v] != 0)
                if (m2[w2->ns[n].v] != (w1->ns[n].v +1) )
                    res = -1;
        }

            // for (VERTEX_t i = 0; i < m->size(); ++i) {
                // if ((*m)[i].first == w1->ns[n].v)
                    // res = ((*m)[i].second == w2->ns[n].v) ? res : -1;
                // if ((*m)[i].second == w2->ns[n].v)
                    // res = ((*m)[i].first == w1->ns[n].v) ? res : -1;
            // }
        n++;
    }
    return res * multiplier;
}

int FPgenerouscmpbase(const neighbors* ns1, const neighbors* ns2, const FP* w1, const FP* w2, std::vector<VERTEX_t>& vertices )
{
    bool embeds = true;
    bool missingvertex = false;
    for (VERTEX_t i = 0; !missingvertex && embeds && i < vertices.size(); i++) {
        if (vertices[i] != EMPTY_VERTEX) {
            for (VERTEX_t j = i+1; !missingvertex && embeds && j < vertices.size(); j++) {
                if (vertices[j] != -1)
                    embeds = embeds && (!ns1->g->am->view.get_edge(i,j)
                        || ns2->g->am->view.get_edge(vertices[i], vertices[j]));
                else
                    missingvertex = true;
            }
        } else {
            missingvertex = true;
        }
    }
    if (!missingvertex)
        return embeds ? 0 : -1;
    if (w1->nscnt == 0)
        return 0;
    return -1;
}

/*
int FPgenerouscmp( const neighbors* ns1, const neighbors* ns2, const FP* w1, const FP* w2, std::vector<vertextype>& vertices, int pos = 0, int idx = 0 ) {
    // acts without consideration of self or parents; looks only downwards
    // does ns2 have every edge that ns1 has?


    if (ns1->g->dim != ns2->g->dim)
        return ns1->g->dim < ns2->g->dim ? 1 : -1;

    if (vertices.size() == 0)
    {
        vertices.resize(ns1->g->dim);
        for (VERTEX_t i = 0; i < ns1->g->dim; i++)
            vertices[i] = -1;
    } else
        if (pos >= w1->nscnt)
            if (FPgenerouscmpbase(ns1, ns2, w1, w2, vertices) == 0)
                return 0;
            else
                return -1;


    if (w1->nscnt > w2->nscnt)
        return -1;

    int minimal = ns1->degrees[w1->ns[w1->nscnt-1].v];

    if (minimal > ns2->degrees[w2->ns[w1->nscnt-1].v])
        return -1;

    /*
    int maxidx;
    for (maxidx = w2->nscnt - 1; maxidx >= 0 && ns2->degrees[w2->ns[maxidx].v] < minimal; --maxidx)
        ;
    maxidx++;


    int res = -1;
    auto verticesbackup = vertices;
/*
    for (VERTEX_t i = idx; res != 0 && pos < w1->nscnt; i++)
    {
        vertices[w1->ns[pos].v] = w2->ns[i].v;
        res = FPgenerouscmp(ns1,ns2,&w1->ns[pos],&w2->ns[i],vertices) == 0)
        res = FPgenerouscmp(ns1,ns2,w1,w2,vertices,pos+1,0);
        if (res != 0)
        {
            res = FPgenerouscmp(ns1,ns2,w1,w2,vertices,pos,i+1);
        }
        if (res != 0)
        {
            res = FPgenerouscmp(ns1,ns2,&w1->ns[pos++],&w2->ns[i],vertices);
        }
    }


    /*
    auto perms2 = getpermutations(maxidx);

    int res = -1;
    auto fixedvertices = vertices;
    for (VERTEX_t i = 0; res != 0 && i < perms2.size(); i++) {
        res = 0;
        vertices = fixedvertices;
        for (int k = 0; k < w1->nscnt; k++) {

            if (vertices[w1->ns[k].v] == -1)
                vertices[w1->ns[k].v] = w2->ns[perms2[i][k]].v;
        }
        // auto fixedvertices2 = vertices;
        for (VERTEX_t j = 0; res == 0 && j < w1->nscnt; ++j) {
            // vertices = fixedvertices2;
            res = FPgenerouscmp(ns1,ns2,&w1->ns[j],&w2->ns[perms2[i][j]],vertices);
        }
    }

    return res;
}
*/

VERTEX_t partition2( std::vector<VERTEX_t> &arr, VERTEX_t start, VERTEX_t end, const neighbors* ns, FP* fpslist ) {
    VERTEX_t pivot = arr[start];
    VERTEX_t count = 0;
    for (VERTEX_t i = start+1;i <= end; i++) {
        if (FPcmp(ns,ns,&fpslist[arr[i]],&fpslist[pivot]) >= 0) {
            count++;
        }
    }

    VERTEX_t pivotIndex = start + count;
    std::swap(arr[pivotIndex],arr[start]);

    VERTEX_t i = start;
    VERTEX_t j = end;
    while (i < pivotIndex && j > pivotIndex) {
        while (FPcmp(ns,ns,&fpslist[arr[i]],&fpslist[pivot]) >= 0) {
            i++;
        }
        while (FPcmp(ns,ns,&fpslist[arr[j]],&fpslist[pivot]) < 0) {
            j--;
        }
        if (i < pivotIndex && j > pivotIndex) {
            std::swap(arr[i++],arr[j--]);
        }
    }
    return pivotIndex;
}

void quickSort2( std::vector<VERTEX_t> &arr, VERTEX_t start, VERTEX_t end,const neighbors* ns, FP* fpslist ) {

    if (start >= end)
        return;

    VERTEX_t p = partition2(arr,start,end,ns,fpslist);

    quickSort2(arr, start, p-1,ns,fpslist);
    quickSort2(arr, p+1, end,ns,fpslist);
}

/*
int partition3( int start, int end, neighbors* ns, FP* fpslist ) {
    int pivot = start;
    int count = 0;
    for (VERTEX_t i = start+1;i <= end; i++) {
        if (FPcmp(ns,ns,&fpslist[i],&fpslist[pivot]) >= 0) {
            count++;
        }
    }

    int pivotIndex = start + count;
    std::swap(fpslist[pivotIndex],fpslist[start]);

    int i = start;
    int j = end;
    while (i < pivotIndex && j > pivotIndex) {
        while (FPcmp(ns,ns,&fpslist[i],&fpslist[pivot]) >= 0) {
            i++;
        }
        while (FPcmp(ns,ns,&fpslist[j],&fpslist[pivot]) < 0) {
            j--;
        }
        if (i < pivotIndex && j > pivotIndex) {
            std::swap(fpslist[i++],fpslist[j--]);
        }
    }
    return pivotIndex;
}

void quickSort3( int start, int end,neighbors* ns, FP* fpslist ) {

    if (start >= end)
        return;

    int p = partition3(start,end,ns,fpslist);

    quickSort3( start, p-1,ns,fpslist);
    quickSort3(p+1, end,ns,fpslist);
}
*/

void sortneighbors( const neighbors* ns, FP* fps, VERTEX_t fpscnt ) {


#ifdef NAIVESORT2
    bool changed = true;
    while (changed) {
        changed = false;
        for (VERTEX_t n = 0; n + 1 < fpscnt; ++n) {
            if (FPcmp(ns,ns,&(fps[n]),&(fps[n+1])) == -1) {
                //std::cout << "...reversing two... n == " << n << "\n";
                //std::cout << "Before swap: fps[n].v ==" << fps[n].v << ", fps[n+1].v == " << fps[n+1].v << "\n";
                FP tmpfp = fps[n];
                fps[n] = fps[n+1];
                fps[n+1] = tmpfp;
                changed = true;
                //std::cout << "After swap: fps[n].v ==" << fps[n].v << ", fps[n+1].v == " << fps[n+1].v << "\n";
            }
        }
    }
    //std::cout << "sorted.\n";
#endif

#ifdef QUICKSORT2
// since commented out, haven't updated to work with VERTEX_t
    std::vector<int> sorted;
    sorted.resize(fpscnt);
    for (VERTEX_t i = 0; i < fpscnt; ++i) {
        sorted[i] = i;
    }
    quickSort2( sorted,0,fpscnt-1, ns, fps);

    std::vector<FP> tmpfp {};
    tmpfp.resize(fpscnt);
    for (VERTEX_t i = 0; i < fpscnt; ++i) {
        tmpfp[i] = fps[sorted[i]];
    }
    for (VERTEX_t i = 0; i < fpscnt; ++i) {
        fps[i] = tmpfp[i];
    }

    // NOTE the code marked "ABSOLUTELY ESSENTIAL" below (it reassigns "parent" to point correctly after the sort)

#endif

}


void takefingerprint( const neighbors* ns, FP* fps, const VERTEX_t fpscnt, const bool& useinvert ) {

    if (fpscnt == 0 || ns == nullptr) {
        return;
    }

    const VERTEX_t dim = ns->g->dim;
    auto sorted = new FP[dim];
    auto sortedinverted = new FP[dim];
    VERTEX_t halfdegree = useinvert ? (dim+1)/2 : dim;
    bool invert = false;
    VERTEX_t idx = 0;
    VERTEX_t invertedidx = 0;

    //std::cout << "fpscnt == " << fpscnt << ", ns.maxdegree == " << ns.maxdegree << "\n";
    VERTEX_t md = ns->maxdegree;
    if (useinvert && ns->maxdegree < halfdegree)
        md = dim - ns->maxdegree;
    //md = dim-1;
    auto sizeofdegree = new VERTEX_t[md+1];
    auto sizeofinverteddegree = new VERTEX_t[md+1];
    for (VERTEX_t d = 0; d <= md; ++d) {
        sizeofdegree[d] = 0;
        sizeofinverteddegree[d] = 0;
        //std::cout << "d == " << d << " \n";
        for (VERTEX_t vidx = 0; vidx < fpscnt; ++vidx) {
            invert = ns->degrees[fps[vidx].v] > halfdegree && useinvert;
            fps[vidx].invert = invert;
            VERTEX_t deg = invert ? dim - ns->degrees[fps[vidx].v] - 1  : ns->degrees[fps[vidx].v];
            if (deg == d) {
                FP* parent = fps[vidx].parent;
                if (parent != nullptr)
                    if (parent->invert == invert) {
                        deg--;
                    }
                bool dupe = false;
                while (!dupe && parent != nullptr) {
                    //std::cout << "Checking dupes: fps[vidx].v == " << fps[vidx].v << ", parent->v == " << parent->v << "\n";
                    dupe = dupe || parent->v == fps[vidx].v;
                    parent = parent->parent;
                }
                //std::cout << "vidx == " << vidx << ", dupe == " << dupe << "\n";
                if (dupe) {
                    fps[vidx].ns = nullptr;
                    fps[vidx].nscnt = 0;
                    fps[vidx].invert = invert;
                } else {
                    VERTEX_t tmpn = 0;
                    VERTEX_t parentv;
                    if (fps[vidx].parent != nullptr) {
                        parentv = fps[vidx].parent->v;
                    } else {
                        parentv = EMPTY_VERTEX;
                    }
                    if (deg > 0 && !invert) {
                        fps[vidx].nscnt = deg;
                        //std::cout << "deg " << deg << ", vidx = " << vidx << "\n";
                        fps[vidx].ns = static_cast<FP*>(malloc(deg * sizeof(FP)));
                        for (VERTEX_t n = 0; n < ns->degrees[fps[vidx].v]; ++n) {
                            VERTEX_t nv = ns->neighborslist[dim*fps[vidx].v + n];
                            if (nv != parentv) {
                                fps[vidx].ns[tmpn].parent = &(fps[vidx]);
                                fps[vidx].ns[tmpn].v = nv;
                                fps[vidx].ns[tmpn].ns = nullptr;
                                fps[vidx].ns[tmpn].nscnt = 0;
                                fps[vidx].ns[tmpn].invert = ns->degrees[fps[vidx].v] > halfdegree;
                                ++tmpn;
                            }
                        }
                        // std::cout << fps[vidx].ns->v << std::endl;
                        // fps[vidx].nscnt = tmpn;
                        takefingerprint( ns, fps[vidx].ns, tmpn, useinvert );
                    } else {
                        if (deg > 0 && invert) {
                            fps[vidx].nscnt = deg;
                            //std::cout << "deg " << deg << ", vidx = " << vidx << ", v = " << fps[vidx].v << " invert";
                            //std::cout << "degree " << ns->degrees[fps[vidx].v] << "\n";
                            fps[vidx].ns = static_cast<FP*>(malloc(deg * sizeof(FP)));
                            for (VERTEX_t n = 0; n < dim - ns->degrees[fps[vidx].v] - 1; ++n) {
                                // std::cout << "Hark also: " << n << ", " << fps[vidx].v << std::endl;
                                // osneighbors(std::cout, ns);
                                VERTEX_t nv = ns->nonneighborslist[dim*fps[vidx].v + n];
                                // for (auto k = 0; k < dim; ++k)
                                    // std::cout << "nnl " << k << ": " << ns->nonneighborslist[dim*fps[vidx].v + k] << ".. ";
                                // std::cout << std::endl;
                                //std::cout << "nv = " << nv << "\n";
                                if (nv != parentv) {
                                    fps[vidx].ns[tmpn].parent = &(fps[vidx]);
                                    fps[vidx].ns[tmpn].v = nv;
                                    // std::cout << "hark: " << nv << std::endl;
                                    fps[vidx].ns[tmpn].ns = nullptr;
                                    fps[vidx].ns[tmpn].nscnt = 0;
                                    fps[vidx].ns[tmpn].invert = ns->degrees[fps[vidx].v] > halfdegree;
                                    ++tmpn;  // tmp keeps a separate count from n in order to account for the omitted parentv
                                }
                            }
                            // std::cout << fps[vidx].ns->v << std::endl;
                            // fps[vidx].nscnt = tmpn;
                            takefingerprint( ns, fps[vidx].ns, tmpn, useinvert );
                        } else {
                            fps[vidx].ns = nullptr;
                            fps[vidx].nscnt = 0;
                            fps[vidx].invert = ns->degrees[fps[vidx].v] > halfdegree;
                        }
                    }
                }
                //++sizeofdegree[d];
                // fps[vidx].parent = fps;
                if (!fps[vidx].invert) {
                    sorted[idx] = fps[vidx];
                    ++idx;
                    ++sizeofdegree[d];
                } else {
                    //std::cout << "fps[vidx].invert == " << fps[vidx].invert << "\n";
                    sortedinverted[invertedidx] = fps[vidx];
                    ++invertedidx;
                    ++sizeofinverteddegree[d];
                }
            }
        }
    }


    VERTEX_t startidx = 0;

    for (VERTEX_t i = 0; i <= md; ++i) {
        FP* fps2 = new FP[sizeofdegree[i]];
        //std::cout << "i, sizeofdegree[i] == " << i << ", " << sizeofdegree[i] << "\n";
        for (VERTEX_t j = 0; j < sizeofdegree[i]; ++j) {
            fps2[j] = sorted[startidx + j];
        }
        sortneighbors( ns, fps2, sizeofdegree[i] );
        for (VERTEX_t j = 0; j < sizeofdegree[i]; ++j) {
            sorted[startidx+j] = fps2[j];
        }
        startidx = startidx + sizeofdegree[i];
        delete[] fps2;
    }
    VERTEX_t startidx2 = 0;
    for (VERTEX_t i = 0; i<=md; ++i) {
        FP* fps2 = new FP[sizeofinverteddegree[i]];
        //std::cout << "i, sizeofinverteddegree[i] == " << i << ", " << sizeofinverteddegree[i] << "\n";
        for (VERTEX_t k = 0; k < sizeofinverteddegree[i]; ++k) {
            fps2[k] = sortedinverted[startidx2 + k];
        }
        sortneighbors( ns, fps2, sizeofinverteddegree[i] );
        for (VERTEX_t j = 0; j < sizeofinverteddegree[i]; ++j) {
            sortedinverted[startidx2+j] = fps2[sizeofinverteddegree[i] - j - 1];
        }
        startidx2 = startidx2 + sizeofinverteddegree[i];
        delete[] fps2;
    }



    // ABSOLUTELY ESSENTIAL CODE NOT TO FORGET WHEN CALLING SORTNEIGHBORS IN ANY OTHER CONTEXT:

    for (VERTEX_t i=0; i < idx; ++i) {  // idx == fpscnt -- nooe
        fps[i] = sorted[i];
        for(VERTEX_t j = 0; j < fps[i].nscnt; ++j) {
            fps[i].ns[j].parent = &fps[i];
        }
    }
    for (VERTEX_t i = 0; i < invertedidx; ++i) {
        fps[i+idx] = sortedinverted[invertedidx - i - 1];
        for(VERTEX_t j = 0; j < fps[i+idx].nscnt; ++j) {
            fps[i+idx].ns[j].parent = &fps[i+idx];
        }

    }
    delete[] sorted;
    delete[] sortedinverted;
    delete[] sizeofdegree;
    delete[] sizeofinverteddegree;
}

FP* startfingerprint( const neighborstype& ns, const bool& useinvert ) {
    VERTEX_t dim = ns.dim;
    auto fp = static_cast<FP*>(malloc(dim * sizeof(FP)));
    for (VERTEX_t j = 0; j < dim; ++j) {
        fp[j].v=j;
        fp[j].ns = nullptr;
        fp[j].nscnt = 0;
        fp[j].parent = nullptr;
        fp[j].invert = useinvert ? ns.degrees[j] >=(dim+1)/2 : false;
    }

    /*
    if (!useinvert)
    {
        FP* fpsorted = (FP*)malloc(dim*sizeof(FP));
        int pos = 0;
        for (int d = dim - 1; d >= 0; --d)
        {
            for (int v = 0; v < dim; ++v)
            {
                if (ns.degrees[v] == d)
                {
                    fpsorted[pos] = fp[v];
                    pos++;
                }
            }
        }
        delete fp;
        return fpsorted;
    }*/
    takefingerprint( &ns, fp, dim, useinvert );
    sortneighbors( &ns, fp, dim );

    return fp;

}

void freefps( FP* fps, VERTEX_t fpscnt ) {
    for( VERTEX_t n = 0; n < fpscnt; ++n ) {
        freefps( fps[n].ns, fps[n].nscnt );
        free(fps[n].ns);
    }
}


// superceded by neighbors class in graphs.h

/*
neighbors<vltype> computeneighborslist( graphtype g ) {
    neighbors<vltype> ns;
    ns.g = g;
    ns.maxdegree = -1;
    ns.neighborslist = (vertextype*)malloc(g.dim * (g.dim) * sizeof(vertextype));
    ns.nonneighborslist = (vertextype*)malloc(g.dim * (g.dim) * sizeof(vertextype));
    ns.degrees = (int*)malloc(g.dim * sizeof(int) );
    int nondegrees[g.dim];
    for (vertextype n = 0; n < g.dim; ++n) {
        ns.degrees[n] = 0;
        for (vertextype i = 0; i < g.dim; ++i) {
            if (g.adjacencymatrix[n*g.dim + i]) {
                ns.neighborslist[n * g.dim + ns.degrees[n]] = i;
                ns.degrees[n]++;
            }
        }
        ns.maxdegree = (ns.degrees[n] > ns.maxdegree ? ns.degrees[n] : ns.maxdegree );
    }
    for (vertextype n = 0; n < g.dim; ++n) {
        nondegrees[n] = 0;
        for (vertextype i = 0; i < g.dim; ++i) {
            if (!g.adjacencymatrix[n*g.dim + i]) {
                ns.nonneighborslist[n*g.dim + nondegrees[n]] = i;
                nondegrees[n]++;
            }
        }
    }
    for (vertextype n = 0; n < g.dim; ++n) {
        if (ns.degrees[n] + nondegrees[n] != g.dim)
            std::cout << "BUG in computeneighborslist\n";
    }

    return ns;
}
*/

/*
int seqtoindex( vertextype* seq, const WORKSPACEINDEX_t idx, const int sz ) {
    if (idx == sz)
        return 0;
    return seq[idx]*sz + seqtoindex( seq, idx+1, sz);
}
*/

bool ispartialisoonlynewest( const graphtype* g1, const graphtype* g2, const graphmorphism* map) {
    bool match = true;
    VERTEX_t i = map->size()-1;
    for (VERTEX_t n = 0; match && (n < map->size()-1); ++n) {
        // match = match && (g1->am[(*map)[n].first*g1->dim + (*map)[i].first] == g2->am[(*map)[n].second*g2->dim + (*map)[i].second]);
        match = match && g1->am->view.get_edge((*map)[n].first, (*map)[i].first) == g2->am->view.get_edge((*map)[n].second, (*map)[i].second);
    }
    return match;
}


bool ispartialiso( const graphtype* g1, const graphtype* g2, graphmorphism* map) {
    bool match = true;
    for (VERTEX_t n = 0; match && n < map->size()-1; ++n) {
        for (VERTEX_t i = n+1; match && i < map->size(); ++i) {
            match = match && g1->am->view.get_edge((*map)[n].first, (*map)[i].first) == g2->am->view.get_edge((*map)[n].second, (*map)[i].second);
            // match = match && (g1->am[(*map)[n].first*g1->dim + (*map)[i].first] == g2->am[(*map)[n].second*g2->dim + (*map)[i].second]);
        }
    }
    return match;
}

bool isiso( const graphtype* g1, const graphtype* g2, const graphmorphism* map ) {
    bool match = true;
    if (g1->dim != g2->dim) {
        return false;
    }
    for (VERTEX_t n = 0; (n < g1->dim-1) && match; ++n ) {
        for (VERTEX_t i = n+1; (i < g1->dim) && match; ++i ) {
            match = match && g1->am->view.get_edge((*map)[n].first, (*map)[i].first) == g2->am->view.get_edge((*map)[n].second, (*map)[i].second);
            // match = match && (g1->am[(*map)[n].first*g1->dim + (*map)[i].first] == g2->am[(*map)[n].second*g2->dim + (*map)[i].second]);
        }
    }
    return match;
}

std::vector<std::vector<VERTEX_t>> getpermutations( const VERTEX_t i ) {
    std::vector<std::vector<VERTEX_t>> res {};
    const std::vector<VERTEX_t> base {0};
    res.push_back(base);
    //std::cout << "getpermutations " << i << "\n";
    if (i == 1)
        return res;
    const std::vector<std::vector<VERTEX_t>> tmp = getpermutations(i-1);

    res.clear();
    for (VERTEX_t j = 0; j < i; ++j) {
        for (VERTEX_t n = 0; n < tmp.size(); ++n) {
            std::vector<VERTEX_t> tmpperm {};
            //std::cout << "tmp[n].size()==" << tmp[n].size() << ", i == " << i << "\n";

            for (VERTEX_t k = 0; k < j; ++k) {
                tmpperm.push_back(tmp[n][k]+1);
            }
            tmpperm.push_back(0);
            for (VERTEX_t k = j+1; k < i; ++k) {
                tmpperm.push_back(tmp[n][k-1]+1);
            }
            res.push_back(tmpperm);
        }
    }
    //std::cout << "i, res.size() == " << i << ", " << res.size() << "\n";
    //for (VERTEX_t j = 0; j < res.size(); ++j) {
    //    std::cout << "j, res[j].size() == " << j << ", " << res[j].size() << "\n";
    //}
    return res;
}


// fastgetpermuations: it turns out to be slower, at least on the graphs tested,
// so for now this feature is not used (what it does is to check each possible permutation
// for being a partial iso; the difficulty is that say a graph of four disjoiht
// isomorphic subgraph, each of size n, has (n!)^4*4!;
// we have huge jumps in runtime by adding one more isomorphic disjoint subgraph
// and it may be that with some work fastgetpermutations speeds such a graph's processing
// time up.

/*
fastgetpermutations pseudocode

in: cnt, index, targetset,
out: add one map per pair {index,t}, t from targetset

*/


/*
void fastgetpermutationscoretmp(int n, const std::vector<vertextype> targetset, const graphtype g1, const FP* fps1,graphmorphism tmppartial, std::vector<graphmorphism>* result) {
    std::cout << n << "\n";
    if (targetset.size()>0){
        std::cout << targetset[0] << "\n";
        graphmorphism newmorph;
        newmorph.push_back (std::pair(targetset[0],targetset[0]));
        result->push_back (newmorph);
    }
    return;
}
*/


bool fastgetpermutationscore( const std::vector<VERTEX_t>* targetset, const graphtype* g1, const graphtype* g2, const FP* fps1, const FP* fps2, const VERTEX_t idx, graphmorphism partialmap, std::vector<graphmorphism>* resptr) {
/*
           if (targetset.size()>0) {
                partialmap.push_back({fps1[idx].v,fps2[targetset[0]].v});
                resptr->push_back(partialmap);
                return true;
            }
    */

    // implicit variable "cnt" == targetset.size

    std::vector<graphmorphism> res {};
    if (targetset->size() <= 1) {
        partialmap.emplace_back(fps1[idx].v,fps2[(*targetset)[0]].v);
        //resptr->push_back(partialmap);
        if (ispartialisoonlynewest(g1,g2,&partialmap)) {
            resptr->push_back(partialmap);
            return true;
        } else {
            //resptr->resize(resptr->size()-1); // can't seem to get to work erase(partialmap->size()-1);
            return false;
        }
    }
    graphmorphism tmppartial {};
    //std::vector<std::thread> t {};
    //t.resize(targetset->size());
    std::vector<std::vector<graphmorphism>> tmpres {};
    tmpres.resize(targetset->size());
    for (VERTEX_t n = 0; n < targetset->size(); ++n) {
        tmppartial = partialmap;
        tmppartial.emplace_back(fps1[idx].v, fps2[(*targetset)[n]].v);

        //t[n] = std::thread(&fastgetpermutationscore, targetset, g1,g2,fps1,fps2,idx+1,tmppartial, &(tmpres[n]));
        //t[n] = std::thread(fastgetpermutationscoretmp,n, targetset, g1, &(*fps1), tmppartial, results); //,targetset,g1,g2,fps1,fps2,idx, tmppartial, &(results[n]));
        std::vector<VERTEX_t> newtargetset {};
        for (VERTEX_t i = 0; i < targetset->size(); ++i) { // this for loop because erase doesn't seem to work
            if (i != n)
                newtargetset.push_back((*targetset)[i]);
        }
        if (ispartialisoonlynewest(g1,g2,&tmppartial)) {
            if (fastgetpermutationscore(&newtargetset,g1,g2,fps1,fps2,idx+1,tmppartial,resptr)) {
                resptr->push_back(tmppartial);
            }
        }

    }


    /*
        for (int n = 0; n < targetset.size(); ++n) {
            t[n].join();
            for (VERTEX_t i = 0; i < results[i].size(); ++i) {
                results->push_back(tmpres[n][i]);
            }
        }
    */
    return true;
}


static bool fastgetpermutations( const std::vector<VERTEX_t>* targetset, const graphtype* g1, const graphtype* g2,
                                 const FP* fps1, const FP* fps2, const AUTCOUNT_t idx, graphmorphism partialmap, std::vector<graphmorphism>* results) {
    // implicit variable "cnt" == targetset.size

#ifdef NOTTHREADED2
// this commented out code has not been updated to VERTEX_t
    std::vector<graphmorphism> res {};
    if (targetset->size() <= 1) {
        partialmap.push_back( {fps1[idx].v,fps2[(*targetset)[0]].v});
        results->push_back(partialmap);
        if (ispartialisoonlynewest(g1,g2,&partialmap)) {
            return true;
        } else {
            results->resize(results->size()-1); // can't seem to get to work erase(partialmap->size()-1);
            return false;
        }
    }
    graphmorphism tmppartial {};

    //std::vector<std::thread> t {};
    //t.resize(targetset.size());

    std::vector<std::vector<graphmorphism>> tmpres {};
    tmpres.resize(targetset->size());
    for (int n = 0; n < targetset->size(); ++n) {
        tmppartial = partialmap;
        tmppartial.push_back( {fps1[idx].v, fps2[(*targetset)[n]].v});

        //t[n] = std::thread(fastgetpermutationscore,n, targetset, g1,g2,&(*fps1),&(*fps2),idx,tmppartial, &(tmpres[n]));
        //t[n] = std::thread(fastgetpermutationscoretmp,n, targetset, g1, &(*fps1), tmppartial, results); //,targetset,g1,g2,fps1,fps2,idx, tmppartial, &(results[n]));
        std::vector<VERTEX_t> newtargetset {};
        for (VERTEX_t i = 0; i < targetset->size(); ++i) { // this for loop because erase doesn't seem to work
            if (i != n)
                newtargetset.push_back((*targetset)[i]);
        }
        if (ispartialisoonlynewest(g1,g2,&tmppartial)) {
            if (fastgetpermutations(&newtargetset,g1,g2,fps1,fps2,idx+1,tmppartial,results)) {
                results->push_back(tmppartial);
            }
        }

    }

    /*
        for (int n = 0; n < targetset.size(); ++n) {
            t[n].join();
            for (VERTEX_t i = 0; i < results[i].size(); ++i) {
                results->push_back(tmpres[n][i]);
            }
        }
    */
#endif

#ifdef THREADED2

    unsigned const thread_count = std::thread::hardware_concurrency();
    //unsigned const thread_count = 1;


    std::vector<graphmorphism> res {};
    if (targetset->size() <= 1) {
        partialmap.emplace_back(fps1[idx].v,fps2[(*targetset)[0]].v);
        //results->push_back(partialmap);
        if (ispartialisoonlynewest(g1,g2,&partialmap)) {
            results->push_back(partialmap);
            return true;
        } else {
            //results->resize(results->size()-1); // can't seem to get to work erase(partialmap->size()-1);
            return false;
        }
    }
    std::vector<graphmorphism> tmppartialv {};
    tmppartialv.resize(targetset->size());
    std::vector<std::future<bool>> t {};
    t.resize(targetset->size());
    bool* tmpbool = new bool[targetset->size()];
    std::vector<bool> boolres {};
    boolres.resize(targetset->size());
    std::vector<std::vector<graphmorphism>> tmpres {};
    tmpres.resize(targetset->size());
    std::vector<std::vector<VERTEX_t>> newtargetsetv {};
    newtargetsetv.resize(targetset->size());
    for (VERTEX_t n = 0; n < targetset->size(); ++n) {
        tmppartialv[n] = partialmap;
        tmppartialv[n].emplace_back(fps1[idx].v, fps2[(*targetset)[n]].v);

        //std::vector<vertextype> newtargetset {};
        newtargetsetv[n].clear();
        for (VERTEX_t i = 0; i < targetset->size(); ++i) { // this for loop because erase doesn't seem to work
            if (i != n)
                newtargetsetv[n].push_back((*targetset)[i]);
        }
    }
    for (VERTEX_t n =0; n < targetset->size(); ++n) {
        tmpbool[n] = ispartialisoonlynewest(g1,g2,&tmppartialv[n]);
        if (tmpbool[n]) {
            tmpres[n].clear();
            t[n] = std::async(&fastgetpermutationscore, &newtargetsetv[n], g1,g2,fps1,fps2,idx+1,tmppartialv[n], &tmpres[n]);
            //boolres[n] = fastgetpermutationscore(&newtargetsetv[n],g1,g2,fps1,fps2,idx+1,tmppartialv[n],&tmpres[n]);
        }
    }

    for (VERTEX_t n = 0; n < targetset->size(); ++n) {
        if (tmpbool[n]) {
            boolres[n] = (t[n].get());
        }
    }
    for (VERTEX_t n = 0; n < targetset->size();++n)
        if (tmpbool[n] && boolres[n])
            for (VERTEX_t i = 0; i < tmpres[n].size(); ++i) {
                results->push_back(tmpres[n][i]);
            }

    /*
        for (int n = 0; n < targetset.size(); ++n) {
            t[n].join();
            for (VERTEX_t i = 0; i < results[i].size(); ++i) {
                results->push_back(tmpres[n][i]);
            }
        }
    */







#endif

#ifdef THREADPOOL2
// again, of dubious import: commented out below has not been updated to VERTEX_t
    //unsigned const thread_count = std::thread::hardware_concurrency();
    //unsigned const thread_count = 1;

    thread_pool* pool = new thread_pool; //if not using the pool feature, uncommenting this leads to a stray thread



    std::vector<graphmorphism> res {};
    if (targetset->size() <= 1) {
        partialmap.push_back( {fps1[idx].v,fps2[(*targetset)[0]].v});
        //results->push_back(partialmap);
        if (ispartialisoonlynewest(g1,g2,&partialmap)) {
            results->push_back(partialmap);
            return true;
        } else {
            //results->resize(results->size()-1); // can't seem to get to work erase(partialmap->size()-1);
            return false;
        }
    }
    std::vector<graphmorphism> tmppartialv {};
    tmppartialv.resize(targetset->size());
    std::vector<std::future<bool>> t {};
    t.resize(targetset->size());
    bool tmpbool[targetset->size()];
    std::vector<bool> boolres {};
    boolres.resize(targetset->size());
    std::vector<std::vector<graphmorphism>> tmpres {};
    tmpres.resize(targetset->size());
    std::vector<std::vector<VERTEX_t>> newtargetsetv {};
    newtargetsetv.resize(targetset->size());
    for (int n = 0; n < targetset->size(); ++n) {
        tmppartialv[n] = partialmap;
        tmppartialv[n].push_back( {fps1[idx].v, fps2[(*targetset)[n]].v});

        //std::vector<vertextype> newtargetset {};
        newtargetsetv[n].clear();
        for (VERTEX_t i = 0; i < targetset->size(); ++i) { // this for loop because erase doesn't seem to work
            if (i != n)
                newtargetsetv[n].push_back((*targetset)[i]);
        }
    }
    for (int n =0; n < targetset->size(); ++n) {
        tmpbool[n] = ispartialisoonlynewest(g1,g2,&tmppartialv[n]);
        if (tmpbool[n]) {
            tmpres[n].clear();
            t[n] = std::async(&fastgetpermutationscore, &newtargetsetv[n], g1,g2,fps1,fps2,idx+1,tmppartialv[n], &tmpres[n]);
            //boolres[n] = fastgetpermutationscore(&newtargetsetv[n],g1,g2,fps1,fps2,idx+1,tmppartialv[n],&tmpres[n]);
        }
    }

    for (int n = 0; n < targetset->size(); ++n) {
        if (tmpbool[n]) {
            boolres[n] = (t[n].get());
        }
    }
    for (int n = 0; n < targetset->size();++n)
        if (tmpbool[n] && boolres[n])
            for (VERTEX_t i = 0; i < tmpres[n].size(); ++i) {
                results->push_back(tmpres[n][i]);
            }

    /*
        for (int n = 0; n < targetset.size(); ++n) {
            t[n].join();
            for (VERTEX_t i = 0; i < results[i].size(); ++i) {
                results->push_back(tmpres[n][i]);
            }
        }
    */







#endif

    delete tmpbool;

    return true;
}


static std::vector<graphmorphism> threadrecurseisomorphisms(const VERTEX_t l, const VERTEX_t permsidx, const graphtype* g1, const graphtype* g2, const VERTEX_t* del,
                                                            const FP* fps1, const FP* fps2, const graphmorphism& parentmap ) {
    //std::vector<graphmorphism> newmaps {};
    std::vector<graphmorphism> results {};
    //results = new std::vector<graphmorphism>;
    std::vector<VERTEX_t> targetset {};
    for (AUTCOUNT_t j = 0; j < permsidx; ++j) {
        targetset.push_back(del[l]+j);
        //std::cout << targetset[targetset.size()-1] << "\n";;
    }
    if (permsidx > 0) {
        fastgetpermutations(&targetset,g1,g2,fps1,fps2,del[l],parentmap,&results);
        return results;
        //fastgetpermutations(targetset,g1,g2,fps1,fps2,del[l],parentmap,&(newmaps));

    }
    //return newmaps;
    return results;
}


static bool threadrecurseisomorphisms2(const VERTEX_t l, const VERTEX_t permsidx, const graphtype* g1, const graphtype* g2, const VERTEX_t* del, const FP* fps1, const FP* fps2, const std::vector<graphmorphism>* parentmaps, const VERTEX_t startidx, const VERTEX_t stopidx, std::vector<graphmorphism>* res) {
    for (AUTCOUNT_t k = startidx; k < stopidx; ++k) {
        std::vector<graphmorphism> gm {};
        gm = threadrecurseisomorphisms(l,permsidx,g1,g2,del,fps1,fps2,(*parentmaps)[k]);
        for (const auto & n : gm)
            res->push_back(n);
        //for (VERTEX_t i = 0; i < tmpnewmaps.size(); ++i) {
        //    res->push_back(tmpnewmaps[i]);
        //}
    }
    return true;
}


std::vector<graphmorphism>* enumisomorphismscore( const neighborstype* ns1, const neighborstype* ns2, const FP* fps1ptr, const FP* fps2ptr ) {
    if (ns1 == nullptr || ns2 == nullptr)
        return {};
    graphtype* g1 = ns1->g;
    graphtype* g2 = ns2->g;
    VERTEX_t dim = g1->dim;
    auto maps = new std::vector<graphmorphism> {};
    auto delptr = static_cast<VERTEX_t*>(malloc((dim + 2) * sizeof(VERTEX_t)));
    if (dim != g2->dim) {
        return maps;
    }
    VERTEX_t delcnt = 0;
    delptr[delcnt] = 0;
    auto delsizes = new VERTEX_t[dim+2];
    auto delsortedbysize = new VERTEX_t[dim+2];
    for (VERTEX_t n = 0; n < dim+2; ++n)
        delsizes[n] = 0;
    delsizes[0] = 1;
    ++delcnt;
    /* seems wrong, commented out (works on automorphisms only, it appears on first glance) */
    for(VERTEX_t n = 0; n < dim-1; ++n ) {
        if (ns1->degrees[fps1ptr[n].v] != ns2->degrees[fps2ptr[n].v])
            return maps; // return empty set of maps
        int res1 = FPcmp(ns1,ns1,&fps1ptr[n],&fps1ptr[n+1]);
        int res2 = FPcmp(ns2,ns2,&fps2ptr[n],&fps2ptr[n+1]);
        if (res1 != res2)
            return maps;  // return empty set of maps
        if (res1 < 0) {
            std::cerr << "Error: not sorted (n == " << n << ", res1 == "<<res1<<")\n";
            return maps;
        }
        if (res1 > 0) {
            delptr[delcnt] = n+1;
            ++delcnt;
            //std::cout << "inc'ed delcnt\n";
        }
        delsizes[delcnt-1]++;
    }
    for (VERTEX_t n = 0; n <= delcnt; ++n) {
        delsortedbysize[n] = n;
    }
    delsizes[delcnt]--;
    struct {
        VERTEX_t* delsizes;
        bool operator()(VERTEX_t a, VERTEX_t b) const { return delsizes[a]<delsizes[b]; }
    }
    customLess;
    customLess.delsizes = delsizes;
    delptr[delcnt] = dim;
    std::sort(&delsortedbysize[0],&delsortedbysize[delcnt],customLess);
    /* Again, puzzling and seems entirely wrong except for automorphisms */
    if (dim > 0)
        if (ns1->degrees[fps1ptr[dim-1].v] != ns2->degrees[fps2ptr[dim-1].v])
            return maps; // return empty set of maps */
    //for (int n = 0; n <= delcnt; ++n) {
    //    std::cout << "delsizes " << delsizes[n] <<  "\n";
    //}

    //for (int n = 0; n < delcnt+1; ++n) {
    //    std::cout << "n "<<n<<"delsortedbysize " << delsortedbysize[n] << " delptr[delsortedbysize[]]= " << delptr[delsortedbysize[n]]<< " "<<delsizes[delsortedbysize[n]] << "\n";
   // }
#ifdef THREADED1
    unsigned const thread_count = std::thread::hardware_concurrency();
    //unsigned const thread_count = 1;
#endif

#ifdef THREADPOOL1
    thread_pool* pool = new thread_pool; //if not using the pool feature, uncommenting this leads to a stray thread
#endif

    //std::pair<vertextype,vertextype> basepair;
    //basepair = {-1,-1};
    std::vector<std::vector<std::vector<VERTEX_t>>> perms {};
    graphmorphism basemap {};
    maps->push_back(basemap);
    VERTEX_t fullmapsize = 0;
    for (VERTEX_t l = 0; l<delcnt; ++l) {
        std::vector<graphmorphism> newmaps {};
        //std::cout << "maps.size == " << maps.size() << "\n";
        VERTEX_t permsidx = delsizes[delsortedbysize[l]]; //delptr[delsortedbysize[l+1]]-delptr[delsortedbysize[l]];
        fullmapsize += permsidx;
        //std::cout << "permsidx = " << permsidx << "\n";
        if (permsidx < MAXFACTORIAL) { // please note MAXFACTORIAL IS 0
            if (permsidx > perms.size())
                perms.resize(permsidx+1);
            if (perms[permsidx].empty())
                perms[permsidx] = getpermutations(permsidx);

            for (auto newmap : *maps) {
                //std::cout << "del[l] == " << del[l] << ", del[l+1] == " << del[l+1] << "delcnt == " << delcnt << "\n";
                //std::vector<std::vector<int>> perm = fastgetpermutations(del[l+1]-del[l],g1,g2,fps1,fps2,del[l]);
                std::vector<std::vector<VERTEX_t>> perm = perms[permsidx];
                for (auto & i : perm) {
                    for (auto j = 0; j < i.size(); ++j) {
                        std::pair<VERTEX_t,VERTEX_t> newpair;
                        //std::cout << "i,j, perm[i][j] == "<<i<<", "<<j<<", "<< perm[i][j]<<"\n";
                        newpair = {fps1ptr[delptr[delsortedbysize[l]]+j].v,fps2ptr[delptr[delsortedbysize[l]]+i[j]].v};
                        newmap.push_back(newpair);
                    }
                    newmaps.push_back(newmap);
                }
            }
            maps->clear();
            for (VERTEX_t i = 0; i < newmaps.size(); ++i ) {
                if (ispartialiso(g1,g2,&newmaps[i])) {
                    maps->push_back(newmaps[i]);
                }
            }
        } else {
            // the case when permsidx >= MAXFACTORIAL


#ifdef NOTTHREADED1
            for (AUTCOUNT_t k = 0; k < maps->size(); ++k) {
                std::vector<VERTEX_t> targetset {};
                for (AUTCOUNT_t j = 0; j < permsidx; ++j) {
                    targetset.push_back(delptr[delsortedbysize[l]]+j);
                    //std::cout << targetset[targetset.size()-1] << "\n";;
                }
                if (permsidx > 0) {
                    fastgetpermutations(&targetset,g1,g2,fps1ptr,fps2ptr,delptr[delsortedbysize[l]],(*maps)[k],&(newmaps));

                }
            }
            maps->clear();
            for (AUTCOUNT_t i = 0; i < newmaps.size(); ++i) {
                //int fullmapsize = 0;
                //for (VERTEX_t j =0; j < l; ++j)
                //    fullmapsize += delsizes[delsortedbysize[j]];
                if (newmaps[i].size() == fullmapsize)
                    maps->push_back(newmaps[i]);


                //if (newmaps[i].size() == delptr[delsortedbysize[l]] + permsidx)
                //    maps->push_back(newmaps[i]);
            }

#endif

#ifdef THREADPOOL1
            std::vector<std::future<std::vector<graphmorphism>>> threadpool;
            threadpool.resize(maps->size());
            //std::vector<std::future<int>> threadpool;
            //std::vector<std::vector<graphmorphism>> rireturn {};
            //threadholder* th = new threadholder;
            std::vector<std::vector<graphmorphism>> res;


            res.resize(maps->size());
            for (int k = 0; k < maps->size(); ++k) {
                //int a = 4;
                //threadpool[k] = pool.submit(std::bind(&threadholder::helloworld,this,a,tmpfps1,g1,&maps));

                threadpool[k] = pool->submit(std::bind(&threadrecurseisomorphisms,l,
                    permsidx,g1, g2, delptr,fps1ptr,fps2ptr, &((*maps)[k])));

                //                bool threadrecurseisomorphisms(int l, int permsidx, graph g1, graph g2, int* del, FP* fps1, FP* fps2, graphmorphism parentmap,std::vector<graphmorphism>* res) {

            }

            //            std::vector<graphmorphism> threadrecurseisomorphisms( const int permsidx, int* del, int k, int l, graph g1, graph g2, FP* fps1, FP* fps2,std::vector<graphmorphism>* maps ) {

            //            for (int m = 0; m < maps.size(); ++m) {
            //                threadpool[m] = pool.submit(std::bind(&Hellytheory::threadfindcovers,this,&Cvrs[m],&es) );
            //            }
            for (int m = 0; m < maps->size(); ++m) {
                while (threadpool[m].wait_for(std::chrono::seconds(0)) == std::future_status::timeout) {
                    pool->run_pending_task();
                }
                //std::vector<graphmorphism> mapreturned = threadpool[m].get();
                //bool mapreturned = threadpool[m].get();
                res[m] = threadpool[m].get();  // don't use the always true boolean return value, it is meaningless
                //threadpool[m].wait();
                //std::cout << "CvrReturned.size() " << CvrReturned.size() << "\n";
                for (int r = 0; r < res[m].size();++r) {
                    newmaps.push_back(res[m][r]);
                }
            }

            maps->clear();
            for (VERTEX_t i = 0; i < newmaps.size(); ++i) {
                if (newmaps[i].size() == (delptr[l] + permsidx))
                    maps->push_back(newmaps[i]);
            }

#endif

#ifdef THREADED1

// below is non-pooled standard threaded, working but not using the concurrent processes as of yet...

            double section = double(maps->size()) / double(thread_count);
            //std::cout << "maps.size() " <<maps.size()<< ", section size: " << section << ", thread_count: " << thread_count << "\n";

            //std::vector<std::future<bool>> t {};

            std::vector<std::future<bool>> t {};
            t.resize(thread_count);
            std::vector<graphmorphism> tmpmaps {};
            std::vector<std::vector<graphmorphism>> res {};
            res.resize(thread_count);
            for (int m = 0; m < thread_count; ++m) {
                const int startidx = int(m*section);
                int stopidx = int((m+1.0)*section);
                //std::cout << "start, stop " << startidx << " " << stopidx<< "\n";
                t[m] = std::async(&threadrecurseisomorphisms2, l,permsidx,g1,g2,delptr,fps1ptr,fps2ptr,maps, startidx, stopidx,&(res[m]));
                //t[m] = std::async(&threadrecurseisomorphisms2, l,permsidx,g1,g2,delptr,fps1ptr,fps2ptr,&maps, startidx, stopidx,&(res[m]));
            }
            //std::vector<std::vector<graphmorphism>> gm {};
            //gm.resize(thread_count);
            for (int m = 0; m < thread_count; ++m) {
                bool returned {};
                const int startidx = int(m*section);
                const int stopidx = int((m+1.0)*section);
                //t[m].join();
                //t[m].detach();
                returned = t[m].get(); // "get" waits for the thread to return
            }
            for (int n = 0; n < res.size(); ++n) {
                for (VERTEX_t i = 0; i < res[n].size(); ++i) {
                    if (res[n][i].size() == (delptr[l] + permsidx)) {
                        newmaps.push_back(res[n][i]);
                        //graphmorphism gm {};
                        //for (VERTEX_t i = 0; i < returned[n].size();++i) {
                        //    gm.push_back(returned[n][i]);
                        //}
                        //newmaps.push_back(gm);
                    }
                }
            }
            maps->clear();
            for (int n = 0; n < newmaps.size();++n) {
                maps->push_back(newmaps[n]);
            }
            //osgraphmorphisms(std::cout,maps);

#endif


        }
    }
    /*std::vector<graphmorphism> res {};
    for (VERTEX_t i = 0; i < maps.size(); ++i ) {
        if (isiso(g1,g2,maps[i])) {
            res.push_back(maps[i]);
        }
    }*/

    free(delptr);
#ifdef THREADPOOL1
    free(pool);
#endif
    //std::vector<graphmorphism>* tmp = new std::vector<graphmorphism>;
    //tmp->clear();

    delete[] delsizes;
    delete[] delsortedbysize;
    return maps;


}

std::vector<graphmorphism>* enumisomorphisms( neighborstype* ns1, neighborstype* ns2 ) {
    if (ns1 == nullptr || ns2 == nullptr)
        return {};
    graphtype* g1 = ns1->g;
    graphtype* g2 = ns2->g;
    std::vector<graphmorphism>* maps = new std::vector<graphmorphism>;
    maps->clear();
    if (g1->dim != g2->dim || ns1->maxdegree != ns2->maxdegree)
        return maps;

    // to do: save time in most cases by checking that ns1 matches ns2

    int dim = g1->dim;

    FP* fps1ptr = (FP*)malloc(dim * sizeof(FP));
    for (VERTEX_t n = 0; n < dim; ++n) {
        fps1ptr[n].v = n;
        fps1ptr[n].ns = nullptr;
        fps1ptr[n].nscnt = 0;
        fps1ptr[n].parent = nullptr;
        fps1ptr[n].invert = ns1->degrees[n] >= int((dim+1)/2);
    }

    takefingerprint(ns1,fps1ptr,dim);

    //sortneighbors(ns1,fps1ptr,dim);


    //osfingerprint(std::cout,ns1,fps1ptr,dim);

    FP* fps2ptr;

    if (g1 == g2)
        fps2ptr = fps1ptr;
    else {
        fps2ptr = (FP*)malloc(dim * sizeof(FP));

        for (VERTEX_t n = 0; n < dim; ++n) {
            fps2ptr[n].v = n;
            fps2ptr[n].ns = nullptr;
            fps2ptr[n].nscnt = 0;
            fps2ptr[n].parent = nullptr;
            fps2ptr[n].invert = ns2->degrees[n] >= static_cast<VERTEX_t>((dim + 1) / 2);
        }

        takefingerprint(ns2,fps2ptr,dim);
        //sortneighbors(ns2,fps2ptr,dim);
    }
    //osfingerprint(std::cout,ns2,fps2,g2.dim);

    //vertextype del[ns1.maxdegree+2];
    //vertextype del[g1.dim+2];

    delete maps;

    maps = enumisomorphismscore(ns1,ns2,fps1ptr,fps2ptr);

    freefps(fps1ptr,g1->dim);
    free(fps1ptr);
    if (fps2ptr != fps1ptr) {
        freefps(fps2ptr,g2->dim);
        free(fps2ptr);
    }

    return maps;
}

EDGE_t edgecnt( const graphtype* g ) {
    EDGE_t res = 0;
    for (VERTEX_t n = 0; n+1 < g->dim; ++n) {
        for (VERTEX_t i = n+1; i < g->dim; ++i) {
            if (g->am->view.get_edge(n,i)) {
                res++;
            }
        }
    }
    return res;
}

bool existsisocore( const neighbors* ns1, const neighbors* ns2, FP* fp1, FP* fp2) {
    FP* parentfps1 = new FP;
    FP* parentfps2 = new FP;
    parentfps1->ns = fp1;
    parentfps1->nscnt = ns1->g->dim;
    parentfps1->invert = true;
    parentfps1->parent = nullptr;
    parentfps2->ns = fp2;
    parentfps2->nscnt = ns2->g->dim;
    parentfps2->invert = true;
    parentfps2->parent = nullptr;

    auto res = (FPcmp(ns1,ns2,parentfps1,parentfps2) == 0 ? true : false );
    delete parentfps1;
    delete parentfps2;
    return res;

}

/* replaced by embedsgenerous
bool existsgenerousisocore( const neighbors* ns1, const neighbors* ns2, FP* fp1, FP* fp2) {
    std::vector<vertextype> vertices {};

    FP* parentfps1 = new FP;
    FP* parentfps2 = new FP;
    parentfps1->ns = fp1;
    parentfps1->nscnt = ns1->g->dim;
    parentfps1->invert = false;
    parentfps1->parent = nullptr;
    parentfps2->ns = fp2;
    parentfps2->nscnt = ns2->g->dim;
    parentfps2->invert = false;
    parentfps2->parent = nullptr;

    auto res= FPgenerouscmp(ns1,ns2,parentfps1,parentfps2,vertices) == 0 ? true : false;
    delete parentfps1;
    delete parentfps2;
    return res;
}*/


bool existsiso( const neighbors* ns1, FP* fps1ptr, const neighbors* ns2) {
    if (ns1 == nullptr || ns2 == nullptr)
        return {};
    graphtype* g1 = ns1->g;
    graphtype* g2 = ns2->g;
    if (g1->dim != g2->dim || ns1->maxdegree != ns2->maxdegree)
        return false;

    // to do: save time in most cases by checking that ns1 matches ns2

    VERTEX_t dim = g1->dim;

    bool responsibletofree = false;

    if (fps1ptr == nullptr) {
        responsibletofree = true;
        FP* fps1ptr = (FP*)malloc(dim * sizeof(FP));
        for (VERTEX_t n = 0; n < dim; ++n) {
            fps1ptr[n].v = n;
            fps1ptr[n].ns = nullptr;
            fps1ptr[n].nscnt = 0;
            fps1ptr[n].parent = nullptr;
            fps1ptr[n].invert = ns1->degrees[n] >= static_cast<VERTEX_t>((dim + 1) / 2);
        }

        takefingerprint(ns1,fps1ptr,dim);

        //sortneighbors(ns1,fps1ptr,dim);


        //osfingerprint(std::cout,ns1,fps1ptr,dim);
    }

    FP* fps2ptr;

    if (g1 == g2)
        fps2ptr = fps1ptr;
    else {
        fps2ptr = (FP*)malloc(dim * sizeof(FP));

        for (VERTEX_t n = 0; n < dim; ++n) {
            fps2ptr[n].v = n;
            fps2ptr[n].ns = nullptr;
            fps2ptr[n].nscnt = 0;
            fps2ptr[n].parent = nullptr;
            fps2ptr[n].invert = ns2->degrees[n] >= static_cast<VERTEX_t>((dim + 1) / 2);
        }

        takefingerprint(ns2,fps2ptr,dim);
        //sortneighbors(ns2,fps2ptr,dim);
    }
    //osfingerprint(std::cout,ns2,fps2,g2.dim);

    //vertextype del[ns1.maxdegree+2];
    //vertextype del[g1.dim+2];

    bool res = existsisocore(ns1,ns2,fps1ptr,fps2ptr);

    if (responsibletofree) {
        freefps(fps1ptr,g1->dim);
        free(fps1ptr);
    }
    if (fps2ptr != fps1ptr) {
        freefps(fps2ptr,g2->dim);
        free(fps2ptr);
    }

    return res;

}


bool existsgenerousiso( const neighbors* ns1, FP* fps1ptr, const neighbors* ns2) {
    if (ns1 == nullptr || ns2 == nullptr)
        return {};
    graphtype* g1 = ns1->g;
    graphtype* g2 = ns2->g;
    if (g1->dim != g2->dim) // || ns1->maxdegree != ns2->maxdegree)
        return false;

    bool res = embedsgenerous(ns1,ns2);
    return res;

     /* BELOW CODE WORKS, BUT ENDEAVORING FOR FASTER CODE USING FINGERPRINTS... TESTING THE WORKING FINGERPRINT CODE AROUND FPgenerouscmp
     auto perm = getpermutations(g1->dim);
     bool all = false;
     for (VERTEX_t i = 0; !all && i < perm.size(); ++i) {
         all = true;
         for (VERTEX_t j = 0; all && j < g1->dim; ++j)
             for (int k = j+1; all && k < g1->dim; ++k)
                 all = !g1->adjacencymatrix[perm[i][j]*g1->dim + perm[i][k]] ||
                     g2->adjacencymatrix[j*g2->dim + k];
     }
     return all; */

    // ------

    // to do: save time in most cases by checking that ns1 matches ns2
/*
    int dim = g1->dim;

    bool responsibletofree = false;

    if (fps1ptr == nullptr) {
        responsibletofree = true;
        /*
        FP* fps1ptr = (FP*)malloc(dim * sizeof(FP));
        for (int n = 0; n < dim; ++n) {
            fps1ptr[n].v = n;
            fps1ptr[n].ns = nullptr;
            fps1ptr[n].nscnt = 0;
            fps1ptr[n].parent = nullptr;
            fps1ptr[n].invert = false; // ns1->degrees[n] >= int((dim+1)/2);
        }

        FP* fps1ptr = startfingerprint(*ns1,false);

        takefingerprint(ns1,fps1ptr,dim, false);

        //sortneighbors(ns1,fps1ptr,dim);


        //osfingerprint(std::cout,ns1,fps1ptr,dim);
    }


    FP* fps2ptr;
    if (g1 == g2)
        fps2ptr = fps1ptr;
    else {
        /*
        fps2ptr = (FP*)malloc(dim * sizeof(FP));

        for (int n = 0; n < dim; ++n) {
            fps2ptr[n].v = n;
            fps2ptr[n].ns = nullptr;
            fps2ptr[n].nscnt = 0;
            fps2ptr[n].parent = nullptr;
            fps2ptr[n].invert = false; // ns2->degrees[n] >= int((dim+1)/2);
        }

        fps2ptr = startfingerprint(*ns2,false);

        takefingerprint(ns2,fps2ptr,dim, false);
        //sortneighbors(ns2,fps2ptr,dim);
    }
    //osfingerprint(std::cout,ns2,fps2,g2.dim);

    //vertextype del[ns1.maxdegree+2];
    //vertextype del[g1.dim+2];


    bool res = existsgenerousisocore(ns1,ns2,fps1ptr,fps2ptr);

    if (responsibletofree) {
        freefps(fps1ptr,g1->dim);
        free(fps1ptr);
    }
    if (fps2ptr != fps1ptr) {
        freefps(fps2ptr,g2->dim);
        free(fps2ptr);
    }

    return res;
*/
}



bool existsiso2(const VERTEX_t* m1, const VERTEX_t* m2, const graphtype* g1, const neighbors* ns1, const graphtype* g2, const neighbors* ns2 )
{
    VERTEX_t dim1 = g1->dim;
    VERTEX_t dim2 = g2->dim;
    if (dim1 != dim2)
        return false;
    bool res;
    /*
    FP* fps1 = new FP[dim1];
    for (vertextype n = 0; n < dim1; ++n) {
        fps1[n].v = n;
        fps1[n].ns = nullptr;
        fps1[n].nscnt = 0;
        fps1[n].parent = nullptr;
        fps1[n].invert = false;
    }*/
    FP* fps1 = startfingerprint(*ns1,true);
    // takefingerprint(ns1,fps1,dim1, true);
    // osfingerprintminimal(std::cout,ns1, fps1,dim1);

    //osfingerprint(std::cout,ns5,fps5,g5.dim);

    /*
    FP* fps2 = new FP[dim2];
    for (vertextype n = 0; n < dim2; ++n) {
        fps2[n].v = n;
        fps2[n].ns = nullptr;
        fps2[n].nscnt = 0;
        fps2[n].parent = nullptr;
        fps2[n].invert = false;
    }*/

    FP* fps2 = startfingerprint(*ns2,true);

    // takefingerprint(ns2,fps2,dim2, true);
    // osfingerprintminimal(std::cout,ns2, fps2,dim2);

    /*
    FP fpstmp5;
    fpstmp5.parent = nullptr;
    fpstmp5.ns = fps5;
    fpstmp5.nscnt = dim;

    FP fpstmp6;
    fpstmp6.parent = nullptr;
    fpstmp6.ns = fps6;
    fpstmp6.nscnt = dim;
    */
    //osfingerprint(std::cout,ns6,fps6,g6.dim);
    //if (FPcmp(ns5,ns6,&fpstmp5,&fpstmp6) == 0) {
    FP* parentfps1 = new FP;
    FP* parentfps2 = new FP;
    if (m1 != nullptr)
        if (FPcmpextends(m1,m2,ns1,ns2,fps1,fps2) == 0) {
            // std::cout << "Fingerprints MATCH\n";
            res = true
            ;
        } else {
            // std::cout << "Fingerprints DO NOT MATCH\n";
            res = false;
        }
    else
    {
        parentfps1->ns = fps1;
        parentfps1->nscnt = dim1;
        parentfps1->invert = true;
        parentfps1->parent = nullptr;
        parentfps2->ns = fps2;
        parentfps2->nscnt = dim2;
        parentfps2->invert = true;
        parentfps2->parent = nullptr;

        if (FPcmp(ns1,ns2,parentfps1,parentfps2) == 0) {
            res = true;
        } else {
            res = false;
        }
    }

    freefps(fps1, dim1);
    freefps(fps2, dim2);
    delete fps1;
    delete fps2;
    delete parentfps1;
    delete parentfps2;
    return res;
}


bool existsiso3(const VERTEX_t* m1, const VERTEX_t* m2, const graphtype* g1, neighbors* ns1, const graphtype* g2, neighbors* ns2 )
// used for debugging fingerprints, does same as existsiso2 except internally uses enumisomorphismscore instead of FPcmp
{
    VERTEX_t dim1 = g1->dim;
    VERTEX_t dim2 = g2->dim;

    if (dim1 != dim2)
        return false;
    bool res;
    FP* fps1 = startfingerprint(*ns1,true);
    // takefingerprint(ns1,fps1,dim1, true);
    FP* fps2 = startfingerprint(*ns2,true);
    // takefingerprint(ns2,fps2,dim2, true);
    FP* parentfps1 = new FP;
    FP* parentfps2 = new FP;
    if (m1 != nullptr)
        if (FPcmpextends(m1,m2,ns1,ns2,fps1,fps2) == 0) {
            // std::cout << "Fingerprints MATCH\n";
            res = true
            ;
        } else {
            // std::cout << "Fingerprints DO NOT MATCH\n";
            res = false;
        }
    else
    {
        parentfps1->ns = fps1;
        parentfps1->nscnt = dim1;
        parentfps1->invert = true;
        parentfps1->parent = nullptr;
        parentfps2->ns = fps2;
        parentfps2->nscnt = dim2;
        parentfps2->invert = true;
        parentfps2->parent = nullptr;
        std::vector<graphmorphism>* morphisms = enumisomorphisms(ns1,ns2);
        res = morphisms->size() > 0;
        delete morphisms;
    }

    freefps(fps1, dim1);
    freefps(fps2, dim2);
    delete fps1;
    delete fps2;
    delete parentfps1;
    delete parentfps2;
    return res;
}

template <typename T, typename Predicate>
void test_all_subsets_bitmask(const std::vector<T>& items, Predicate test_fn) {
    const std::size_t n = items.size();
    // Guard against bitshift overflow (64-bit integer holds up to 63 bits safely for loop bound)
    if (n >= 64) return;

    const std::uint64_t total_subsets = 1ULL << n;
    std::vector<T> current_subset;
    current_subset.reserve(n); // Allocate once to prevent heap churn

    for (std::uint64_t mask = 0; mask < total_subsets; ++mask) {
        current_subset.clear();

        for (std::size_t i = 0; i < n; ++i) {
            if ((mask >> i) & 1ULL) {
                current_subset.push_back(items[i]);
            }
        }

        if (test_fn(current_subset)) {

            // Handle passing subset (e.g., print, increment counter, or return early)
        }
    }
}

void enumsizedsubsets(const size_t sizestart, const size_t sizeend, size_t* seq, size_t start, size_t stop, std::vector<size_t>* res) {
    if (start > stop)
        return;
    if (sizestart >= sizeend) {
        for (size_t i = 0; i < sizeend; ++i)
            res->push_back(seq[i]);
        return;
    }
    // pseudo code:
    //      for each n in [start,stop-1]
    //          call enumsizedsubsets on (s + n), sizestart+1,sizeend, n+1,stop;
    //          call enumsizedsubsets on s, sizestart,sizeend, n+1, stop

    auto newseq = new size_t[sizestart+1];
    for (size_t i = 0; i < sizestart; ++i) {
        newseq[i] = seq[i];
    }
    newseq[sizestart] = start;
    enumsizedsubsets(sizestart+1,sizeend,newseq,start+1,stop,res);
    delete[] newseq;
    enumsizedsubsets(sizestart,sizeend,seq,start+1,stop,res);
}

bool embeds( const neighbors* ns1, FP* fp, const neighbors* ns2, const AUTCOUNT_t mincnt ) {
    //graphtype* g1 = ns1->g;
    graphtype* g2 = ns2->g;
    VERTEX_t dim1 = ns1->g->dim;
    VERTEX_t dim2 = g2->dim;
    if (dim2 < dim1)
        return false;
    // = nchoosek(dim2,dim1);
    //int* subsets = (int*)malloc(numberofsubsets*dim1*sizeof(int));
    std::vector<size_t> subsets {};
    enumsizedsubsets(0,dim1,nullptr,0,dim2,&subsets);
    AUTCOUNT_t numberofsubsets = subsets.size() / dim1;
    /*if (numberofsubsets*dim1 != subsets.size()) {
        std::cout << "Counting error in 'embeds': "<< numberofsubsets << " != "<<subsets.size()<< "\n";
        return false;
    }*/
    AUTCOUNT_t cnt = 0;
    auto gtemp = new graphtype(dim1);
    for (AUTCOUNT_t n = 0; cnt < mincnt && n < numberofsubsets; ++n) {
        for (VERTEX_t i = 0; i < dim1; ++i) {
            VERTEX_t g2vertex1 = subsets[dim1*n + i];
            for (VERTEX_t j = 0; j < dim1; ++j) {
                VERTEX_t g2vertex2 = subsets[dim1*n + j];
                gtemp->am->view.write_edge(i,j,g2->am->view.get_edge(g2vertex1,g2vertex2));
            }
        }

        // note this code obviously might be much faster
        // when instead simply checking iso for the identity map
        // (that is, allowing the subsets above to be a larger set
        // that contains rearrangements of things already in the set)
        //nstemp->computeneighborslist();
        auto nstemp = new neighbors(gtemp);
        cnt = (existsiso(ns1,fp,nstemp) ? cnt+1 : cnt);
        //res = res || existsiso( ns1, fp, nstemp );
        free(nstemp);

    }
    free(gtemp);

    //free(subsets);
    return cnt >= mincnt;
}

class quicktest
{
public:
    virtual ~quicktest() = default;

    // Multi-word bit-packed test (overridden by subclasses like kconnectedtest)

    virtual bool test(VERTEX_t* testseq) {return false;};

    // Default fallback unpacks bitset -> VERTEX_t[] and calls legacy test(VERTEX_t*)
    virtual bool test_bits(const uint64_t* __restrict subset_bits) const {
        return false;
    }

    // Single-word convenience wrapper for dim <= 64 (used by enumsizedsubsets64)
    bool test_mask(uint64_t mask) const {
        return test_bits(&mask);
    }
};

class embedsinducedquicktest : public quicktest {
public:
    graphtype* gtemp;
    const graphtype* g2;
    const neighbors* ns1;
    FP* fp;
    const VERTEX_t dim1;
    const VERTEX_t dim2;
    bool test(VERTEX_t* testseq) override {
        for (VERTEX_t i = 0; i < dim1; ++i) {
            VERTEX_t g2vertex1 = testseq[i];
            for (VERTEX_t j = 0; j < dim1; ++j) {
                VERTEX_t g2vertex2 = testseq[j];
                gtemp->am->view.write_edge(i,j,g2->am->view.get_edge(g2vertex1,g2vertex2));
            }
        }

        bool resbool;
        auto nstemp = new neighbors(gtemp);
        resbool = existsiso(ns1,fp,nstemp);
        free(nstemp);
        return resbool;
    }
    embedsinducedquicktest( graphtype* gtempin, const graphtype* g2in, const neighbors* ns1in, FP* fpin, const VERTEX_t dim1in, const VERTEX_t dim2in)
        : gtemp{gtempin}, g2{g2in}, ns1{ns1in}, fp{fpin}, dim1{dim1in}, dim2{dim2in} {}

};

class embedsgenerousquicktest : public quicktest {
    // g2 is the parent graph and ns1 is the one seeking to be embedded
public:
    graphtype* gtemp;
    const graphtype* g2;
    const neighbors* ns1;
    FP* fp;
    const VERTEX_t dim1;
    const VERTEX_t dim2;
    bool test(VERTEX_t* testseq) override {
        for (VERTEX_t i = 0; i < dim1; ++i) {
            VERTEX_t g2vertex1 = testseq[i];
            for (VERTEX_t j = 0; j < dim1; ++j) {
                VERTEX_t g2vertex2 = testseq[j];
                gtemp->am->view.write_edge(i,j,g2->am->view.get_edge(g2vertex1,g2vertex2));
            }
        }

        auto nstemp = new neighbors(gtemp);
        bool resbool = existsgenerousiso(ns1, fp, nstemp);
        // if (resbool) {
            // std::cout << "testseq: ";
            // for (VERTEX_t i = 0; i < dim1; ++i) {
                // std::cout << testseq[i];
            // }
            // std::cout << std::endl;
        // }
        free(nstemp);
        return resbool;
    }
    embedsgenerousquicktest( graphtype* gtempin, const graphtype* g2in, const neighbors* ns1in, FP* fpin, const VERTEX_t dim1in, const VERTEX_t dim2in)
        : gtemp{gtempin}, g2{g2in}, ns1{ns1in}, fp{fpin}, dim1{dim1in}, dim2{dim2in} {}

};



bool enumsizedsubsetsquick(VERTEX_t sizestart, VERTEX_t sizeend, VERTEX_t* seq, VERTEX_t start, VERTEX_t stop, size_t* cnt, const size_t mincnt, quicktest* test) {
    if (start > stop)
        return false;
    if (sizestart >= sizeend) {
        //for (VERTEX_t i = 0; i < sizeend; ++i) {
        if (test->test(seq)) {
            ++(*cnt);
            if (*cnt >= mincnt)
                return true;
        }
        //res->push_back(seq[i]);
        return false;
    }
    // pseudo code:
    //      for each n in [start,stop-1]
    //          call enumsizedsubsets on (s + n), sizestart+1,sizeend, n+1,stop;
    //          call enumsizedsubsets on s, sizestart,sizeend, n+1, stop

    auto newseq = new VERTEX_t[sizestart+1];
    for (VERTEX_t i = 0; i < sizestart; ++i) {
        newseq[i] = seq[i];
    }
    newseq[sizestart] = start;
    if (enumsizedsubsetsquick(sizestart + 1, sizeend, newseq, start + 1, stop, cnt, mincnt, test)) {
        delete[] newseq;
        return true;
    }
    if (enumsizedsubsetsquick(sizestart, sizeend, seq, start + 1, stop, cnt, mincnt, test)) {
        delete[] newseq;
        return true;
    }
    delete[] newseq;
    return false;
}




// Iterates all k-subsets of {0 .. stop - 1} in a single 64-bit register (requires stop <= 64)
bool enumsizedsubsets64(VERTEX_t k,
                        VERTEX_t stop,
                        size_t* cnt,
                        const size_t mincnt,
                        quicktest* test)
{
    if (k == 0) {
        if (test->test_mask(0ULL)) {
            ++(*cnt);
            return *cnt >= mincnt;
        }
        return false;
    }
    if (k > stop || stop > 64) {
        return false;
    }

    // Initial k-bit mask: lowest k bits set to 1
    uint64_t mask = (k == 64) ? ~0ULL : ((1ULL << k) - 1);
    const uint64_t limit = (stop == 64) ? ~0ULL : ((1ULL << stop) - 1);

    while (mask != 0 && mask <= limit) {
        if (test->test_mask(mask)) {
            ++(*cnt);
            if (*cnt >= mincnt) {
                return true;
            }
        }
        if (k == 64) break;

        // Gosper's hack: advances `mask` to the next 64-bit integer with `k` set bits
        uint64_t c = mask & -mask;
        uint64_t r = mask + c;
        if (r == 0) break; // Overflowed 64 bits
        mask = (((r ^ mask) >> 2) / c) | r;
    }
    return false;
}

#include <cstddef>
#include <cstdint>

// Assumes `subset_bits` is a zero-initialized array of `words_for_size(stop)` uint64_t words
// and `test->test_bits(subset_bits, num_words)` tests the bit-packed subset directly.
bool enumsizedsubsetsquick_bits(VERTEX_t sizestart,
                                VERTEX_t sizeend,
                                uint64_t* __restrict subset_bits,
                                VERTEX_t start,
                                VERTEX_t stop,
                                size_t* cnt,
                                const size_t mincnt,
                                quicktest* test)
{
    if (sizestart >= sizeend) {
        if (test->test_bits(subset_bits)) {
            ++(*cnt);
            if (*cnt >= mincnt) {
                return true;
            }
        }
        return false;
    }

    // Prune: not enough remaining elements in [start, stop) to reach sizeend
    if (start >= stop || (stop - start) < (sizeend - sizestart)) {
        return false;
    }

    const size_t w_idx = start >> 6;
    const uint64_t mask = 1ULL << (start & 63);

    // 1. Include `start` in the bit-packed subset
    subset_bits[w_idx] |= mask;
    if (enumsizedsubsetsquick_bits(sizestart + 1, sizeend, subset_bits, start + 1, stop, cnt, mincnt, test)) {
        subset_bits[w_idx] &= ~mask; // Clean up bit before returning
        return true;
    }
    subset_bits[w_idx] &= ~mask; // Backtrack: clear `start`

    // 2. Exclude `start` from the bit-packed subset
    return enumsizedsubsetsquick_bits(sizestart, sizeend, subset_bits, start + 1, stop, cnt, mincnt, test);
}




bool embedsquick( const neighbors* ns1, FP* fp, const neighbors* ns2, const AUTCOUNT_t mincnt ) {
    //graphtype* g1 = ns1->g;
    graphtype* g2 = ns2->g;
    VERTEX_t dim1 = ns1->g->dim;
    VERTEX_t dim2 = g2->dim;
    if (dim2 < dim1)
        return false;
    AUTCOUNT_t numberofsubsets; // = nchoosek(dim2,dim1);
    //int* subsets = (int*)malloc(numberofsubsets*dim1*sizeof(int));
    //std::vector<int> subsets {};
    //enumsizedsubsets(0,dim1,nullptr,0,dim2,&subsets);
    //numberofsubsets = subsets.size()/dim1;
    /*if (numberofsubsets*dim1 != subsets.size()) {
        std::cout << "Counting error in 'embeds': "<< numberofsubsets << " != "<<subsets.size()<< "\n";
        return false;
    }*/

    AUTCOUNT_t cnt = 0;
    auto gtemp = new graphtype(dim1);
    auto test = new embedsinducedquicktest(gtemp,g2,ns1,fp,dim1,dim2);

    bool resbool = enumsizedsubsetsquick(0,dim1,nullptr,0,dim2,&cnt,mincnt, test);

        // note this code obviously might be much faster
        // when instead simply checking iso for the identity map
        // (that is, allowing the subsets above to be a larger set
        // that contains rearrangements of things already in the set)
        //nstemp->computeneighborslist();

    delete gtemp;
    delete test;

    //free(subsets);
    return resbool;
}
bool embedsgenerousquick( const neighbors* ns1, FP* fp, const neighbors* ns2, const AUTCOUNT_t mincnt ) {
    graphtype* g1 = ns1->g;
    graphtype* g2 = ns2->g;
    VERTEX_t dim1 = ns1->g->dim;
    VERTEX_t dim2 = g2->dim;
    if (dim2 < dim1)
        return false;
    if (dim1 == 0)
        return true;

    /* WAY too repetitive (slow):
    auto perms = getpermutations(dim2);
    bool embeds = false;
    for (int p = 0; !embeds && p < perms.size(); ++p)
    {
        embeds = true;
        for (VERTEX_t i = 0; embeds && i < dim1; ++i)
        {
            for (VERTEX_t j = i+1; embeds && j < dim1; ++j)
                embeds = embeds && !g1->adjacencymatrix[i*dim1+j]
                        || g2->adjacencymatrix[perms[p][i]*dim2+perms[p][j]];
        }
    }
    return embeds; */



    AUTCOUNT_t cnt = 0;
    auto gtemp = new graphtype(dim1);
    auto test = new embedsgenerousquicktest(gtemp,g2,ns1,fp,dim1,dim2);

    bool resbool = enumsizedsubsetsquick(0,dim1,nullptr,0,dim2,&cnt,mincnt, test);

    // note this code obviously might be much faster
    // when instead simply checking iso for the identity map
    // (that is, allowing the subsets above to be a larger set
    // that contains rearrangements of things already in the set)
    //nstemp->computeneighborslist();

    delete gtemp;
    delete test;

    //free(subsets);
    return resbool;
}

static bool embedsgenerousbase( const neighbors* ns1, const neighbors* ns2, const std::vector<VERTEX_t>& vertices )
{
    bool embeds = true;
    VERTEX_t dim1 = ns1->g->dim;
    VERTEX_t dim2 = ns2->g->dim;
    for (VERTEX_t i = 0; embeds && i < dim1; ++i)
    {
        for (VERTEX_t j = i+1; embeds && j < dim1; ++j)
        {
            embeds = embeds && (!ns1->g->am->view.get_edge(i,j) || ns2->g->am->view.get_edge(vertices[i],vertices[j]));
        }
    }
    // for (int n = 0; n < vertices.size(); ++n)
        // if (vertices[n] == -1)
            // std::cout << "Incomplete\n";
        // std::cout << n << ": " << vertices[n] << "\n";
    return embeds;
}

// keep a stack of pos1, pos2 pairs
// repeat until embedsgenerousbase returns true:
// ...find a missing vertex to fill in as follows:
// ......v1 = next unassigned pos1.v
// ......v2 = next unassigned pos2.v: mark CHANGED true
// ......if pos2 exceeded, undo last vertex assigned; while pos2 exceeded undo last vertex assigned
// ......if pos1 exceeded, if CHANGED (vertices changed) then repost start of pos stack and start again

// challenge one: sequentially iterate through all pos1, pos2 structs
// challenge two: progress and regress vertices

// bool getnext( fpstackitem& current, & fpstack, vertices, verticesback )
// {
//  while (true)
//    while vertices(current) assigned and not at end
//          current = getnext
//      if not vertices(current) assigned
//          return true;
//      else
//        if at end and changed
//              current = first;
//              changed = false;
//          else (at end and not changed)
//              return false;
//
// }

struct fpstackitem
{
    VERTEX_t pos1, pos2;
    FP *fp1, *fp2;
};


bool embedsgenerousgetnext( const neighborstype* ns1,
    const neighborstype* ns2,
    fpstackitem& current, std::vector<fpstackitem>& fpstack,
    std::vector<VERTEX_t>& vertices,
    std::vector<VERTEX_t>& verticesback,
    VERTEX_t& missingvertexcount,
    bool& verticeschanged )
{
    while (true)
    {
        while (current.pos1 < current.fp1->nscnt && vertices[current.fp1->ns[current.pos1].v] != EMPTY_VERTEX)
            current.pos1++;
        if (current.pos1 < current.fp1->nscnt)
        {
            while (current.pos2 < current.fp2->nscnt && (verticesback[current.fp2->ns[current.pos2].v] != EMPTY_VERTEX
                || ns2->degrees[current.fp2->ns[current.pos2].v] < ns1->degrees[current.fp1->ns[current.pos1].v]))
                current.pos2++;
            if (current.pos2 < current.fp2->nscnt)
            {
                // if (vertices[current.fp1->ns[current.pos1].v] == -1
                    // && verticesback[current.fp2->ns[current.pos2].v] == -1)
                // {
                    return true;
                // }
            } else
                return false;

        }
        // if at end
        if (verticeschanged && !fpstack.empty())
        {
            current = fpstack.front();
            verticeschanged = false;
            current.pos1 = 0;
            current.pos2 = 0;
            return embedsgenerousgetnext( ns1, ns2, current, fpstack, vertices, verticesback, missingvertexcount, verticeschanged);
        } else
            return false; // when fpstack.size == 0 ?
    }
}

static bool embedsgenerousstack( const neighbors* ns1, const neighbors* ns2,
                                 fpstackitem current,
                                 std::vector<fpstackitem>& fpstack,
                                 std::vector<VERTEX_t>& vertices,
                                 std::vector<VERTEX_t>& verticesback,
                                 VERTEX_t& missingvertexcount,
                                 bool& verticeschanged)
{

    vertices[current.fp1->ns[current.pos1].v] = current.fp2->ns[current.pos2].v;
    verticesback[current.fp2->ns[current.pos2].v] = current.fp1->ns[current.pos1].v;
    verticeschanged = true;
    if (missingvertexcount <= 1)
    {
        missingvertexcount--;
        return embedsgenerousbase(ns1,ns2,vertices);
    }
    missingvertexcount--;
    fpstack.push_back(current);

    // bool embedsgenerousstack
    // {
    //  assignvertices( current )
    //  missingvertices--
    //  changed = true;
    //  fpstack push back current
    //  embedsgenerousbase? return true
    //  current -> child,
    //  while (not b1 = getnext) or (not b2 = embedsgenerousstack)
    //      pop back -> child
    //      unassign vertex
    //      child.pos2++;
    //  return b1 and b2
    // }

    fpstackitem child;
    child.fp1 = &current.fp1->ns[current.pos1];
    child.fp2 = &current.fp2->ns[current.pos2];
    child.pos1 = 0;
    child.pos2 = 0;
    bool b1, b2;
    while (true)
    {
        b1 = embedsgenerousgetnext(ns1,ns2,child,fpstack,vertices,verticesback,missingvertexcount,verticeschanged);
        b2 = b1 && embedsgenerousstack(ns1,ns2,child,fpstack,vertices,verticesback,missingvertexcount,verticeschanged);
        if (b2)
            break;
        if (fpstack.empty())
            break;
        if (!b1)
        {
            child = fpstack.back();
            fpstack.pop_back();
        }
        vertices[child.fp1->ns[child.pos1].v] = EMPTY_VERTEX;
        verticesback[child.fp2->ns[child.pos2].v] = EMPTY_VERTEX;
        missingvertexcount++;
        child.pos2++;
    }
    return b2;
}





bool embedsgenerous( const neighbors* ns1, const neighbors* ns2 )
{
    // WAY improved above "quick" above

    FP* fp1 = startfingerprint(*ns1, false);
    // takefingerprint(ns1,fp1,ns1->g->dim, false);
    FP* fp2 = startfingerprint(*ns2, false);
    // takefingerprint(ns2,fp2,ns2->g->dim, false);

    FP* parentfps1 = new FP;
    FP* parentfps2 = new FP;
    parentfps1->ns = fp1;
    parentfps1->nscnt = ns1->g->dim;
    parentfps1->invert = false;
    parentfps1->parent = nullptr;
    parentfps2->ns = fp2;
    parentfps2->nscnt = ns2->g->dim;
    parentfps2->invert = false;
    parentfps2->parent = nullptr;

    std::vector<VERTEX_t> vertices {};
    std::vector<VERTEX_t> verticesback {};
    for (VERTEX_t i = 0; i < ns1->g->dim; ++i)
        vertices.push_back(EMPTY_VERTEX);
    for (VERTEX_t i = 0; i < ns2->g->dim; ++i)
        verticesback.push_back(EMPTY_VERTEX);
    auto mv = ns1->g->dim;
    bool verticeschanged = false;
    // osfingerprintminimal(std::cout, ns1, fp1, mv);
    bool r;
    std::vector<fpstackitem> fpstack {};
    fpstackitem fpsistart;
    fpsistart.pos1 = 0;
    fpsistart.pos2 = 0;
    fpsistart.fp1 = parentfps1;
    fpsistart.fp2 = parentfps2;
    r = embedsgenerousgetnext(ns1, ns2, fpsistart, fpstack, vertices, verticesback, mv, verticeschanged);
    if (r)
        r = embedsgenerousstack( ns1, ns2, fpsistart, fpstack, vertices, verticesback, mv, verticeschanged);
    // r = embedsgenerousinternal( ns1, ns2, parentfps1, parentfps2, vertices, verticesback, mv, 0,0);
    freefps(fp1,ns1->g->dim);
    freefps(fp2,ns2->g->dim);
    delete parentfps1;
    delete parentfps2;
    return r;
}

void partitionintoncomponents( const VERTEX_t size, const VERTEX_t n, std::vector<VERTEX_t*>& partitions ) {
    // similar to setitrmaps, but allows a specified size
    partitions.clear();
    if (n == 0 || n == EMPTY_VERTEX)
        return;
    bool endedvar = false;
    std::vector<VERTEX_t> sequence {};
    sequence.resize(size);
    for (VERTEX_t i = 0; i < size; ++i)
        sequence[i] = 0;
    endedvar = size == 0;
    while (!endedvar) {
        auto subsets = new VERTEX_t[size];
        VERTEX_t max = 0;
        VERTEX_t count = EMPTY_VERTEX;
        auto elts = new bool[size];
        for (VERTEX_t i = 0; i < size; ++i)
        {
            // subsets[i] = new setitrsubset(setA);
            memset(elts, false, size*sizeof(bool));
            for (VERTEX_t j = 0; j < size; ++j)
            {
                elts[j] = sequence[j] == i;
                // elts[subsetmaker->lookupidx(j)] = sequence[j] == i;
                // subsets[i]->itrint->elts[j] = sequence[j] == i;
                max = max < sequence[j] ? sequence[j] : max;
                if (elts[j]) {
                    subsets[j] = i;
                    count = count != EMPTY_VERTEX && count > i ? count : i;
                }
            }

        }
        delete[] elts;
        if (count == EMPTY_VERTEX)
            count = 0;
        else
            ++count;
        if (count == n)
            partitions.push_back(subsets);
        else
            delete[] subsets;

        VERTEX_t j = size;
        bool incrementable = false;
        endedvar = false;
        while (j > 1 && !incrementable)
        {
            --j;
            VERTEX_t i = j == 0 ? EMPTY_VERTEX : j-1;
            while (!incrementable && i != EMPTY_VERTEX)
                incrementable = sequence[j] <= sequence[i--];
        }
        if (incrementable)
        {
            sequence[j]++;
            for (VERTEX_t k = j+1; k < size; ++k)
                sequence[k] = 0;

        } else
            endedvar = true;
    }
}

// check if VERTEX_t is correct in mincnt here...
bool hastopologicalminorquick2( const neighbors* childns, const neighbors* parentns, const VERTEX_t mincnt ) {
    graphtype* childg = childns->g;
    graphtype* parentg = parentns->g;
    VERTEX_t childdim = childns->g->dim;
    VERTEX_t parentdim = parentg->dim;
    if (parentdim < childdim)
        return false;

    if (parentdim == childdim) {
        VERTEX_t newmincnt = mincnt;
        FP* fp = startfingerprint(*childns,false);
        // takefingerprint(childns,fp,childns->g->dim,false);
        if (newmincnt == 1) {
            if (embedsgenerousquick(childns, fp, parentns, 1))
                return true;
            else return false;
        } else {
            newmincnt -= embedsgenerouscount(childns, fp, parentns);
            if (newmincnt <= 0)
                return true;
            else
                return false;
        }

    }

    std::vector<VERTEX_t*> partitions;
    std::vector<std::pair<VERTEX_t,VERTEX_t>> childedges {};
    for (VERTEX_t i = 0; i < childdim; ++i)
        for (VERTEX_t j = i+1; j < childdim; ++j)
            if (childg->am->view.get_edge(i,j))
                childedges.emplace_back(i,j);

    partitionintoncomponents(parentdim - childdim,childedges.size(), partitions);

    std::vector<size_t> subsets {};
    enumsizedsubsets(0,childdim,nullptr,0,parentdim,&subsets);
    const AUTCOUNT_t subsetscount = subsets.size()/childdim;

    bool res = false;
    for (AUTCOUNT_t s = 0; !res && s < subsetscount; ++s) {
        for (AUTCOUNT_t i = 0; !res && i < partitions.size(); ++i) {
            auto minorg = new graphtype(childdim);
            // memset(minorg->am, false, sizeof(bool)*minorg->dim*minorg->dim);
            for (EDGE_t j = 0; !res && j < childedges.size(); ++j) {
                VERTEX_t a = subsets[s*childdim + childedges[j].first];
                VERTEX_t b = subsets[s*childdim + childedges[j].second];
                // std::cout << "a==" << a << ", b==" << b << std::endl;
                std::vector<VERTEX_t> partvertices {};
                VERTEX_t delta = 0;
                for (VERTEX_t l = 0; l < parentdim - childdim; ++l) {
                    if (partitions[i][l] == j)
                        partvertices.push_back(l + delta);
                    if (subsets[s*childdim + l] == l + delta)
                        delta++;
                }
                auto portiong = new graphtype(partvertices.size()+2);
                // memset(portiong->am, false, sizeof(bool)*portiong->dim*portiong->dim);
                bool connecteda = false;
                bool connectedb = false;
                for (VERTEX_t l = 0; (!connecteda || !connectedb) && l < partvertices.size(); ++l) {
                    if (parentg->am->view.get_edge(partvertices[l],a)) {
                        portiong->am->view.set_edge(partvertices.size(),l);
                        connecteda = true;
                    }
                    if (parentg->am->view.get_edge(partvertices[l],b)) {
                        portiong->am->view.set_edge(partvertices.size()+1,l);
                        connectedb = true;
                    }
                }
                if (!connecteda || !connectedb) {
                    portiong->am->view.write_edge(partvertices.size(),partvertices.size()+1,parentg->am->view.get_edge(a,b));
                    // portiong->am[partvertices.size()*portiong->dim + partvertices.size()+1] = parentg->am[a*parentg->dim + b];
                    // connectedb = parentg->am[a*parentg->dim + b];
                    connectedb = parentg->am->view.get_edge(a,b);
                    portiong->am->view.write_edge(partvertices.size()+1,partvertices.size(),parentg->am->view.get_edge(b,a));
                    // portiong->am[(partvertices.size()+1)*portiong->dim + partvertices.size()] = parentg->am[b*parentg->dim + a];
                    // connecteda = parentg->am[b*parentg->dim + a];
                    connecteda = parentg->am->view.get_edge(b,a);
                    if (!connecteda || !connectedb)
                        continue;
                }

                // for (auto v : partvertices)
                    // std::cout << v << " ";
                // std::cout << std::endl;
                for (int u = 0; u < partvertices.size(); ++u) {
                    for (int v = u+1; v < partvertices.size(); ++v) {
                        portiong->am->view.write_edge(u,v,parentg->am->view.get_edge(partvertices[u],partvertices[v]));
                        // portiong->am[u*portiong->dim+v] =
                            // parentg->am[partvertices[u]*parentdim+partvertices[v]];
                        // portiong->am[v*portiong->dim+u] =
                            // parentg->am[partvertices[v]*parentdim+partvertices[u]];
                    }
                }


                auto portionns = new neighborstype(portiong);
                // std::cout << "portiong:" <<"\n";
                // osadjacencymatrix(std::cout , portiong);
                // std::cout << "\n";
                minorg->am->view.write_edge(childedges[j].first,childedges[j].second,
                pathsbetweenmin(portiong, portionns, partvertices.size(), partvertices.size()+1, 1));
                // minorg->am[childedges[j].first*minorg->dim + childedges[j].second] =
                    // pathsbetweenmin(portiong, portionns, partvertices.size(), partvertices.size()+1, 1);
                // minorg->am[childedges[j].second*minorg->dim + childedges[j].first] =
                    // minorg->am[childedges[j].first*minorg->dim + childedges[j].second];
                delete portionns;
                delete portiong;
            }

            // std::cout << "minorg:" <<"\n";
            // osadjacencymatrix(std::cout, minorg);

            auto minorns = new neighborstype(minorg);

            FP* fp = startfingerprint(*childns,false);
            // takefingerprint(childns,fp,childns->g->dim,false);
            VERTEX_t newmincnt = mincnt;
            if (newmincnt == 1) {
                if (embedsgenerousquick(childns, fp, minorns, 1))
                    res = true;
            } else {
                auto ec = embedsgenerouscount(childns,fp,minorns);
                if (ec >= newmincnt)
                {
                    res = true;
                    newmincnt = EMPTY_VERTEX;
                } else
                    newmincnt -= ec;
            }
            delete minorns;
            delete minorg;
        }
    }
    for (auto p : partitions)
        delete p;
    return res;
}

static bool hastopologicalminorquick3core(const neighbors* childns, FP* childfp, neighbors* playns, neighbors* minorns, const graphtype& parentg,
                                          const std::vector<size_t>& subsets, const EDGE_t subsetsoffset, const EDGE_t mincnt ) {
    graphtype* childg = childns->g;
    graphtype* playg = playns->g;
    graphtype* minorg = minorns->g;
    VERTEX_t minordim = minorg->dim;
    VERTEX_t childdim = childg->dim;
    VERTEX_t playdim = playg->dim;
    VERTEX_t parentdim = parentg.dim;
    if (playdim < childdim)
        return false;

    if (playdim == childdim) {
        EDGE_t newmincnt = mincnt;
        bool res;
        if (newmincnt == 1) {
            if (embedsgenerousquick(childns, childfp, playns, 1))
                res = true;
            else res = false;
            return res;
        } else {
            auto ec = embedsgenerouscount(childns,childfp,minorns);
            if (ec >= newmincnt)
            {
                newmincnt = EMPTY_VERTEX;
                return true;
            } else
            {
                newmincnt -= ec;
                return false;
            }
        }
    }

    VERTEX_t i = 0;
    bool res = false;
    while (i < childdim && !res) {
        VERTEX_t j = i+1;
        while (j < childdim && !res) {
            if (!minorg->am->view.get_edge(i,j)) {
                const VERTEX_t u = subsets[subsetsoffset*childdim + i];
                const VERTEX_t v = subsets[subsetsoffset*childdim + j];
                auto newnewplayg = new graphtype(playdim);
                copygraph(playg, newnewplayg);
                // Erroneous code commented out:
                // for (int m = 0; m < playdim; ++m) {
                    // bool found = false;
                    // if (m != u && m != v)
                        // for (int l = 0; !found && l < childdim; ++l)
                            // found = found || (subsets[subsetsoffset*childdim + l] == m);
                    // if (!found) {
                        // newnewplayg->adjacencymatrix[u*playdim + m] = parentg.adjacencymatrix[u*parentdim + m];
                        // newnewplayg->adjacencymatrix[v*playdim + m] = parentg.adjacencymatrix[v*parentdim + m];
                        // newnewplayg->adjacencymatrix[m*playdim + u] = parentg.adjacencymatrix[m*parentdim + u];
                        // newnewplayg->adjacencymatrix[m*playdim + v] = parentg.adjacencymatrix[m*parentdim + v];
                    // }
                // }
                for (VERTEX_t t = 0; t < childdim; ++t) {
                    VERTEX_t w = subsets[subsetsoffset*childdim + t];
                    if (w != u && w != v) {
                        for (VERTEX_t m = 0; m < parentdim; ++m) {
                            if (m != u && m != v) {
                                newnewplayg->am->view.clear_edge(m,w);
                                // newnewplayg->am[m*parentdim + w] = false;
                                // newnewplayg->am[w*parentdim + m] = false;
                            }
                        }
                    }
                }
                auto newnewplayns = new neighborstype(newnewplayg);
                std::vector<std::vector<VERTEX_t>> outpaths {};
                pathsbetweentuples( newnewplayg, newnewplayns, u, v, outpaths );
                if (!outpaths.empty()) {
                    auto newminorg = new graphtype(childdim);
                    copygraph(minorg, newminorg);
                    // std::cout << "i == " << i << " (" << u << "), j == " << j << " (" << v << ")\n";
                    newminorg->am->view.set_edge(i,j);
                    // newminorg->am[i*childdim + j] = true;
                    // newminorg->am[j*childdim + i] = true;
                    auto newminorns = new neighborstype(newminorg);
                    for (EDGE_t k = 0; k < outpaths.size(); ++k) {
                        if (outpaths[k].size() > 2) {
                            auto newplayg = new graphtype(playdim);
                            copygraph(playg, newplayg);
                            for (EDGE_t l = 1; l+1 < outpaths[k].size(); ++l) {
                                for (int m = 0; m < playdim; ++m) {
                                    newplayg->am->view.clear_edge(m,outpaths[k][l]);
                                    // newplayg->am[m*playdim + outpaths[k][l]] = false;
                                    // newplayg->am[outpaths[k][l]*playdim + m] = false;
                                }
                            }
                            newplayg->am->view.clear_edge(u,v);
                            // newplayg->am[u*playdim + v] = false;
                            // newplayg->am[v*playdim + u] = false;
                            auto newplayns = new neighborstype(newplayg);
                            res = res || hastopologicalminorquick3core(childns, childfp, newplayns, newminorns, parentg, subsets, subsetsoffset, mincnt );
                            delete newplayns;
                            delete newplayg;
                        } else {
                            playg->am->view.clear_edge(u,v);
                            // playg->am[u*playdim + v] = false;
                            // playg->am[v*playdim + u] = false;
                            auto newplayns = new neighborstype(playg);
                            res = res || hastopologicalminorquick3core(childns,childfp,newplayns,newminorns,parentg, subsets, subsetsoffset, mincnt );
                            delete newplayns;
                        }
                    }
                    delete newminorns;
                    delete newminorg;
                }
                delete newnewplayns;
                delete newnewplayg;
            }
            j++;
        }
        i++;
    }
    if (res) {
        // osadjacencymatrix(std::cout, minorg);
        // std::cout << "\n";
        // osadjacencymatrix(std::cout, playg);
        // std::cout << "\n\n";
        return true;
    }
    if (!res) {
        size_t newmincnt = mincnt;
        if (newmincnt == 1) {
            if (existsgenerousiso(childns, childfp, minorns)) {
                // std::cout << "passing minor graph:\n";
                // osadjacencymatrix(std::cout,minorg);
                // std::cout << "\n";
                // for (VERTEX_t i = 0; i < childdim; ++i)
                    // std::cout << subsets[subsetsoffset*childdim + i] << " ";
                // std::cout << std::endl;

                res = true;
            }
            else res = false;
        } else {
            auto ec = embedsgenerouscount(childns, childfp, minorns);
            if (ec >= newmincnt)
            {
                res = true;
                newmincnt = INT_MAX;
            } else
            {
                res = false;
                newmincnt -= ec;
            }
        }

    }
    return res;
}

bool hastopologicalminorquick3( const neighbors* childns, const neighbors* parentns, const EDGE_t mincnt ) {

    graphtype* childg = childns->g;
    graphtype* parentg = parentns->g;
    VERTEX_t childdim = childns->g->dim;
    VERTEX_t parentdim = parentg->dim;
    if (parentdim < childdim)
        return false;
    std::vector<size_t> subsets {};
    enumsizedsubsets(0,childdim,nullptr,0,parentdim,&subsets);
    const int subsetscount = subsets.size()/childdim;

    FP* childfp = startfingerprint(*childns,false);
    // takefingerprint(childns,childfp,childns->g->dim,false);

    bool res = false;
    for (EDGE_t s = 0; !res && s < subsetscount; ++s) {
        auto playgraph = new graphtype(parentdim);
        copygraph(parentg,playgraph);
        auto minorg = new graphtype(childdim);
        // for (VERTEX_t i = 0; i < childdim; ++i) {
            // int a = subsets[s*childdim + i];
            // for (int b = 0; b < parentdim; ++b) {
                // playgraph->adjacencymatrix[a*parentdim + b] = false;
                // playgraph->adjacencymatrix[b*parentdim + a] = false;
            // }
        // }
        auto playns = new neighborstype(playgraph);
        auto minorns = new neighborstype(minorg);
        res = res || hastopologicalminorquick3core(childns,childfp,playns,minorns,*parentg,subsets,s,mincnt);
        // if (res) {
            // for (VERTEX_t i = 0; i < childdim; ++i)
                // std::cout << subsets[s*childdim + i] << " ";
            // std::cout << std::endl;
        // }

        delete playns;
        delete playgraph;
        delete minorns;
        delete minorg;
    }

    freefps(childfp,childdim);

    return res;


}

// labelled as algorithm 4:
static bool graphextendstotopologicalminorcore( const neighborstype* parentns, const neighborstype* childns, FP* childfp,
                                                neighborstype* minorns, const bool& minornschanged, const VERTEX_t* vertices, std::vector<std::vector<VERTEX_t>>& usedvertices,
                                                const std::vector<VERTEX_t>& reverselookup, const VERTEX_t startvertex, const EDGE_t edgecount, const EDGE_t childedgecount, const VERTEX_t mincnt ) {
    const auto parentg = parentns->g;
    const auto childg = childns->g;
    auto minorg = minorns->g;
    // osadjacencymatrix(std::cout, &g);
    // std::cout << "\n";
    bool res = false;
    if (minornschanged && edgecount >= childedgecount) {
        VERTEX_t newmincnt = mincnt;
        minorns->computeneighborslist();

        if (newmincnt == 1) {
            // std::cout << "res being false...\n";
            // osadjacencymatrix(std::cout, minorg);
            // std::cout << "\n";

            // osadjacencymatrix(std::cout, childg);
            // std::cout << "\n";

            if (existsgenerousiso(childns, childfp, minorns)) {
                // std::cout << "passing minor graph:\n";
                // osadjacencymatrix(std::cout,minorg);
                // std::cout << "\n";
                // for (VERTEX_t i = 0; i < childg->dim; ++i)
                // std::cout << vertices[i] << " ";
                // std::cout << std::endl;
                res = true;
            }
        }
        if (res)
            return true;
    }


    /*
    for (VERTEX_t i = 0; i < childg->dim; ++i)
        if (usedvertices[vertices[i]].size() != 1 || usedvertices[vertices[i]][0] != vertices[i])
            std::cout << "Error\n";

    for (VERTEX_t i = 0; i < parentg->dim; ++i) {
        std::cout << "Vertex (parent): " << i << "\n";
        for (VERTEX_t j = 0; j < usedvertices[i].size(); ++j) {
            std::cout << usedvertices[i][j] << " ";
        }
        std::cout << std::endl;
    }*/

    for (VERTEX_t u = startvertex; !res && u < parentg->dim; ++u) {
        if (usedvertices[u].empty()) {
            usedvertices[u].push_back(u);
            usedvertices[u].push_back(EMPTY_VERTEX);
            res = res || graphextendstotopologicalminorcore( parentns, childns, childfp, minorns,
                     true, vertices, usedvertices, reverselookup, u, edgecount, childedgecount, mincnt );
            usedvertices[u].clear();
        } else {
            auto a = usedvertices[u][0];
            auto i = reverselookup[a];
            if ((i == -1 || a != u) && usedvertices[u].back() != -1)
                continue;
            // bool broken = false;
            // for (int m = 1; !broken && m+1 < usedvertices[u].size(); ++m)
            // broken = broken || usedvertices[usedvertices[u][m]].back() == -1;
            // if (broken)
            // continue;
            // if (usedvertices[u].size() == 2)
            // std::cout << "uFound " << usedvertices[u][0] << " " << usedvertices[u][1] << "\n";
            for (VERTEX_t k = 0; !res && k < parentns->degrees[u]; ++k) {
                auto l = parentns->neighborslist[u*parentg->dim + k];
                if (l < u)
                    continue;
                if (!usedvertices[l].empty()) {
                    auto b = usedvertices[l][0];
                    auto j = reverselookup[b];
                    if ((j == EMPTY_VERTEX || b != l) && usedvertices[l].back() != EMPTY_VERTEX)
                        continue;

                    // bool broken = false;
                    // for (int m = 1; !broken && m+1 < usedvertices[l].size(); ++m)
                    // broken = broken || usedvertices[usedvertices[l][m]].back() == -1;
                    // if (broken)
                    // continue;
                    // if (usedvertices[l].size() == 2)
                    // std::cout << "lFound " << usedvertices[l][0] << " " << usedvertices[l][1] << "\n";
                    // if (usedvertices[l].size() == 2 && usedvertices[l][0] == 6)
                    // std::cout << "Found " << usedvertices[l][1] << "\n";
                    // if (a == 4 && reverselookup[1] == -1 && l == 1)
                    // std::cout << "a is 4... " << b << "\n";
                    if (a != b) {
                        if (i != -1 && j != -1 && !minorg->am->view.get_edge(i,j)) {
                            // auto usedverticescopy = usedvertices;
                            // auto upath = usedvertices[u];
                            // auto lpath = usedvertices[l];
                            // std::cout << "adding edge " << a << " " << b << ": \n";
                            // for (int w = 0; w < usedvertices[u].size(); ++w) {
                            // std::cout << usedvertices[u][w] << " ";
                            // }
                            // std::cout << "; ";
                            // for (int w = 0; w < usedvertices[l].size(); ++w) {
                            // std::cout << usedvertices[l][w] << " ";
                            // }
                            // std::cout << std::endl;
                            // for (int m = 1; m < usedvertices[u].size()-1; ++m)
                            // usedvertices[usedvertices[u][m]].push_back(-1);
                            // for (int m = 1; m < usedvertices[l].size()-1; ++m)
                            // usedvertices[usedvertices[l][m]].push_back(-1);
                            if (a != u) {
                                // for (int m = 1; m+1 < usedvertices[u].size(); ++m)
                                    // usedvertices[usedvertices[u][m]].push_back(-1);
                                // usedvertices[u].push_back(-1);
                                usedvertices[u].pop_back();
                            }
                            if (b != l) {
                                // for (int m = 1; m+1 < usedvertices[l].size(); ++m)
                                    // usedvertices[usedvertices[l][m]].push_back(-1);
                                // usedvertices[l].push_back(-1);
                                usedvertices[l].pop_back();
                            }
                            minorg->am->view.set_edge(i,j);
                            // minorg->am[i*minorg->dim + j] = true;
                            // minorg->am[j*minorg->dim + i] = true;
                            // minorns->computeneighborslist();
                            res = res || graphextendstotopologicalminorcore( parentns, childns, childfp, minorns,
                                    true, vertices, usedvertices, reverselookup, u, edgecount+1, childedgecount, mincnt );
                            minorg->am->view.clear_edge(i,j);
                            // minorg->am[i*minorg->dim + j] = false;
                            // minorg->am[j*minorg->dim + i] = false;
                            // minorns->computeneighborslist();
                            if (a != u) {
                                // std::vector<vertextype> temppath {a};
                                // usedvertices[u].pop_back();
                                // for (int m = 1; m+1 < usedvertices[u].size(); ++m)
                                    // usedvertices[usedvertices[u][m]].pop_back(); // remove trailing -1
                                // for (int m = 1; m < upath.size(); ++m) {
                                // temppath.push_back(upath[m]);
                                // usedvertices[upath[m]] = temppath;
                                // }
                                usedvertices[u].push_back(EMPTY_VERTEX);
                            }
                            if (b != l) {
                                // usedvertices[l].pop_back();
                                // for (int m = 1; m+1 < usedvertices[l].size(); ++m)
                                    // usedvertices[usedvertices[l][m]].pop_back(); // remove trailing -1
                                // std::vector<vertextype> temppath {b};
                                // for (int m = 1; m < lpath.size(); ++m) {
                                // temppath.push_back(lpath[m]);
                                // usedvertices[lpath[m]] = temppath;
                                // }
                                usedvertices[l].push_back(EMPTY_VERTEX);
                            }
                        } else {
                            if (i != EMPTY_VERTEX && j == EMPTY_VERTEX) {
                                usedvertices[l].pop_back();
                                if (u != a)
                                    usedvertices[u].pop_back();
                                std::vector<VERTEX_t> utemp = usedvertices[u];
                                std::vector<VERTEX_t> ltemp = usedvertices[l];
                                for (VERTEX_t o = 0; o < ltemp.size(); ++o) {
                                    utemp.push_back(ltemp[ltemp.size()-o-1]);
                                    usedvertices[ltemp[ltemp.size()-o-1]] = utemp;
                                }
                                usedvertices[ltemp[0]].push_back(EMPTY_VERTEX);
                                res = res || graphextendstotopologicalminorcore( parentns, childns, childfp, minorns,
                                    false, vertices, usedvertices, reverselookup, ltemp[0], edgecount, childedgecount, mincnt );
                                usedvertices[ltemp[0]].pop_back();
                                std::vector<VERTEX_t> temp = {};
                                for (VERTEX_t o = 0; o < ltemp.size(); ++o) {
                                    temp.push_back(ltemp[o]);
                                    usedvertices[ltemp[o]] = temp;
                                }
                                usedvertices[l].push_back(EMPTY_VERTEX);
                                if (u != a)
                                    usedvertices[u].push_back(EMPTY_VERTEX);
                            } else
                            if (i == EMPTY_VERTEX && j != EMPTY_VERTEX) {
                                usedvertices[u].pop_back();
                                if (l != b)
                                    usedvertices[l].pop_back();
                                std::vector<VERTEX_t> utemp = usedvertices[u];
                                std::vector<VERTEX_t> ltemp = usedvertices[l];
                                for (VERTEX_t o = 0; o < utemp.size(); ++o) {
                                    ltemp.push_back(utemp[utemp.size()-o-1]);
                                    usedvertices[utemp[utemp.size()-o-1]] = ltemp;
                                }
                                usedvertices[utemp[0]].push_back(EMPTY_VERTEX);
                                res = res || graphextendstotopologicalminorcore( parentns, childns, childfp, minorns,
                                    false, vertices, usedvertices, reverselookup, utemp[0], edgecount, childedgecount, mincnt );
                                usedvertices[utemp[0]].pop_back();
                                std::vector<VERTEX_t> temp = {};
                                for (VERTEX_t o = 0; o < utemp.size(); ++o) {
                                    temp.push_back(utemp[o]);
                                    usedvertices[utemp[o]] = temp;
                                }
                                usedvertices[u].push_back(EMPTY_VERTEX);
                                if (l != b)
                                    usedvertices[l].push_back(EMPTY_VERTEX);
                            }
                        }

                    }
                }
                else {

                    if (usedvertices[u].back() == EMPTY_VERTEX)
                        usedvertices[u].pop_back();
                    auto temp = usedvertices[u];
                    temp.push_back(l);
                    temp.push_back(EMPTY_VERTEX);
                    usedvertices[l] = temp;

                    res = res || graphextendstotopologicalminorcore( parentns, childns, childfp, minorns, false, vertices, usedvertices, reverselookup, u, edgecount, childedgecount, mincnt );
                    usedvertices[l].clear();
                    if (i == EMPTY_VERTEX || u != a)
                        usedvertices[u].push_back(EMPTY_VERTEX);
                }

            }
        }
    }

    return res;
}

// labelled as algorithm 4
bool graphextendstotopologicalminor( const neighborstype* parentns,
        const VERTEX_t* vertices, const neighborstype* childns, FP* childfp, const EDGE_t mincnt ) {
    auto parentg = parentns->g;
    auto childg = childns->g;
    std::vector<std::vector<VERTEX_t>> usedvertices;
    usedvertices.resize(parentg->dim);
    for (VERTEX_t i = 0; i < parentg->dim; ++i) {
        usedvertices[i].clear();
    }
    for (VERTEX_t i = 0; i < childg->dim; ++i) {
        usedvertices[vertices[i]].push_back(vertices[i]);
    }
    std::vector<VERTEX_t> reverselookup;
    reverselookup.resize(parentg->dim);
    for (VERTEX_t i = 0; i < parentg->dim; ++i) {
        reverselookup[i] = EMPTY_VERTEX;
    }
    for (VERTEX_t i = 0; i < childg->dim; ++i) {
        reverselookup[vertices[i]] = i;
    }
    auto minorg = new graphtype((childg->dim));
    // memset(minorg->adjacencymatrix,false,sizeof(bool)*minorg->dim*minorg->dim);
    for (VERTEX_t i = 0; i < childg->dim; ++i) {
        for (VERTEX_t j = 0; j < childg->dim; ++j) {
            minorg->am->view.write_edge(i,j,parentg->am->view.get_edge(vertices[i],vertices[j]));
            // minorg->am[i*minorg->dim + j] = parentg->am[vertices[i]*parentg->dim + vertices[j]];
        }
    }
    auto minorns = new neighborstype(minorg, false);
    auto res = graphextendstotopologicalminorcore(parentns,childns,childfp,minorns,true,vertices,usedvertices,reverselookup,
        0,edgecnt(minorg),edgecnt(childg),mincnt);
    delete minorns;
    delete minorg;
    return res;

}


bool graphextendstominorcore( const neighborstype* parentns, const neighborstype* childns, FP* childfp,
        neighborstype* minorns, const bool& minornschanged, const VERTEX_t* vertices, std::vector<std::vector<VERTEX_t>>& usedvertices,
        const std::vector<VERTEX_t>& reverselookup, const VERTEX_t startvertex, const EDGE_t edgecount, const EDGE_t childedgecount, const AUTCOUNT_t mincnt ) {
    auto parentg = parentns->g;
    auto childg = childns->g;
    auto minorg = minorns->g;

    bool res = false;
    if (minornschanged && edgecount >= childedgecount) {
        AUTCOUNT_t newmincnt = mincnt;
        minorns->computeneighborslist();
        // FP* fp = startfingerprint(*childns,false);
        // takefingerprint(childns,fp,childns->g->dim,false);
        if (newmincnt == 1) {
            // std::cout << "res being false...\n";
            // osadjacencymatrix(std::cout, minorg);
            // std::cout << "\n";

            // osadjacencymatrix(std::cout, childg);
            // std::cout << "\n";

            if (existsgenerousiso(childns, childfp, minorns)) {
                // std::cout << "passing minor graph:\n";
                // osadjacencymatrix(std::cout,minorg);
                // std::cout << "\n";
                // for (VERTEX_t i = 0; i < childg->dim; ++i)
                // std::cout << vertices[i] << " ";
                // std::cout << std::endl;
                res = true;
            }
        }
    }

    for (VERTEX_t u = startvertex; !res && u < parentg->dim; ++u) {
        auto a = usedvertices[u][0];
        auto i = reverselookup[a];
        auto minorg2 = new graphtype((childg->dim));
        copygraph(minorg, minorg2);
        auto localedgecount = edgecount;
        auto minorns2 = new neighborstype(minorg2, false);
        for (VERTEX_t k = 0; !res && k < parentns->degrees[u]; ++k) {
            auto l = parentns->neighborslist[u*parentg->dim + k];
            if (l < u)
                continue;
            auto b = usedvertices[l][0];
            if (a != b) {
                auto j = reverselookup[b];
                // if (i == j || i == -1 || j == -1)
                // std::cout<< "error, i == " << i << ", j == " << j << ", a == " << a << ", b == " << b << std::endl;
                if (i != EMPTY_VERTEX && j != EMPTY_VERTEX && !minorg2->am->view.get_edge(i,j)) {
                    minorg2->am->view.set_edge(i,j);
                    // minorg2->am[i*minorg->dim + j] = true;
                    // minorg2->am[j*minorg->dim + i] = true;
                    // minorns->computeneighborslist();
                    res = res || graphextendstominorcore( parentns, childns, childfp, minorns2, true, vertices, usedvertices,
                        reverselookup, u, ++localedgecount,childedgecount,  mincnt );
                    // if (a != u || b != l) {
                        // minorg->adjacencymatrix[i*minorg->dim + j] = false;
                        // minorg->adjacencymatrix[j*minorg->dim + i] = false;
                    // minorns->computeneighborslist();
                    // }
                } else {
                    if (i == EMPTY_VERTEX && j != EMPTY_VERTEX) {
                        copygraph(minorg, minorg2);
                        std::vector<VERTEX_t> atemp = usedvertices[a];
                        // for (int m = 0; m < parentg->dim; ++m) {
                            // if (usedvertices[m] == a) {
                                // usedvertices[m] = b;
                                // atemp.push_back(m);
                            // }
                        // }
                        for (VERTEX_t m = 1; m < usedvertices[a].size(); ++m) {
                            usedvertices[usedvertices[a][m]] = {b};
                        }
                        usedvertices[a] = {b};
                        // auto minorg2 = new graphtype((childg->dim));
                        // copygraph(minorg, minorg2);
                        // auto minorns2 = new neighborstype(minorg2);
                        localedgecount = edgecount;
                        res = res || graphextendstominorcore( parentns, childns, childfp, minorns, false, vertices, usedvertices,
                            reverselookup, u, edgecount, childedgecount, mincnt );
                        // delete minorns2;
                        // delete minorg2;

                        for (VERTEX_t n = 0; n < atemp.size(); ++n) {
                            usedvertices[atemp[n]] = {a};
                        }
                        usedvertices[a] = atemp;
                    } else
                    if (i != EMPTY_VERTEX && j == EMPTY_VERTEX) {
                        copygraph(minorg, minorg2);
                        std::vector<VERTEX_t> btemp = usedvertices[b];
                        // for (int m = 0; m < parentg->dim; ++m) {
                            // if (usedvertices[m] == b) {
                                // usedvertices[m] = a;
                                // btemp.push_back(m);
                            // }
                        // }
                        // auto minorg2 = new graphtype((childg->dim));
                        // copygraph(minorg, minorg2);
                        // auto minorns2 = new neighborstype(minorg2);
                        for (VERTEX_t m = 1; m < usedvertices[b].size(); ++m) {
                            usedvertices[usedvertices[b][m]] = {a};
                        }
                        usedvertices[b] = {a};
                        localedgecount = edgecount;
                        res = res || graphextendstominorcore( parentns, childns, childfp, minorns, false, vertices, usedvertices,
                            reverselookup, u, edgecount, childedgecount, mincnt );
                        // delete minorns2;
                        // delete minorg2;

                        for (VERTEX_t n = 0; n < btemp.size(); ++n) {
                            usedvertices[btemp[n]] = {b};
                        }
                        usedvertices[b] = btemp;
                    } else
                    if (i == EMPTY_VERTEX && j == EMPTY_VERTEX) {
                        // auto usedverticescopy = usedvertices;
                        copygraph(minorg, minorg2);
                        // std::vector<vertextype> btemp {};
                        // for (int m = 0; m < parentg->dim; ++m) {
                            // if (usedvertices[m] == b) {
                                // usedvertices[m] = a;
                                // btemp.push_back(m);
                            // }
                        // }
                        auto atemp = usedvertices[a];
                        auto btemp = usedvertices[b];
                        for (VERTEX_t m = 1; m < usedvertices[b].size(); ++m) {
                            usedvertices[a].push_back(usedvertices[b][m]);
                            usedvertices[usedvertices[b][m]] = {a};
                        }
                        usedvertices[a].push_back(l);
                        usedvertices[l] = {a};
                        localedgecount = edgecount;
                        res = res || graphextendstominorcore( parentns, childns, childfp, minorns, false, vertices, usedvertices,
                            reverselookup, a, edgecount, childedgecount, mincnt );
                        // delete minorns2;
                        // delete minorg2;

                        // for (int n = 0; n < btemp.size(); ++n) {
                            // usedvertices[btemp[n]] = b;
                        // }

                        usedvertices[a] = atemp;
                        usedvertices[b] = btemp;
                        for (VERTEX_t m = 1; m < usedvertices[b].size(); ++m) {
                            usedvertices[usedvertices[b][m]] = {b};
                        }
                        // usedvertices = usedverticescopy;
                    }
                }

            }
        }
        delete minorns2;
        delete minorg2;
    }

    // if (res) {
        // for (VERTEX_t i = 0; i < parentg->dim; ++i) {
            // std::cout << usedvertices[i] << " ";
        // }
        // std::cout << std::endl;
        // osadjacencymatrix(std::cout, minorg);
        // std::cout << std::endl;
    // }


    return res;
}




bool graphextendstominor( const neighborstype* parentns,
        const VERTEX_t* vertices, const neighborstype* childns, FP* childfp, const AUTCOUNT_t mincnt ) {
    auto parentg = parentns->g;
    auto childg = childns->g;

    std::vector<std::vector<VERTEX_t>> usedvertices;
    usedvertices.resize(parentg->dim);
    for (VERTEX_t i = 0; i < parentg->dim; ++i) {
        usedvertices[i] = {i};
    }
    // for (VERTEX_t i =0 ; i < childg->dim; ++i) {
        // usedvertices[vertices[i]] = vertices[i];
    // }
    std::vector<VERTEX_t> reverselookup;
    reverselookup.resize(parentg->dim);
    for (VERTEX_t i = 0; i < parentg->dim; ++i) {
        reverselookup[i] = -1;
    }
    for (VERTEX_t i = 0; i < childg->dim; ++i) {
        reverselookup[vertices[i]] = i;
    }
    auto minorg = new graphtype((childg->dim));
    // memset(minorg->adjacencymatrix,false,sizeof(bool)*minorg->dim*minorg->dim);
    for (VERTEX_t i = 0; i < childg->dim; ++i) {
        for (VERTEX_t j = 0; j < childg->dim; ++j) {
            minorg->am->view.write_edge(i,j,parentg->am->view.get_edge(vertices[i],vertices[j]));
            // minorg->am[i*minorg->dim + j] = parentg->am[vertices[i]*parentg->dim + vertices[j]];
        }
    }
    auto minorns = new neighborstype(minorg, false);

    auto res = graphextendstominorcore(parentns,childns,childfp,minorns,true,vertices,usedvertices,reverselookup,0,
        edgecnt(minorg), edgecnt(childg), mincnt);
    delete minorns;
    delete minorg;
    return res;

}

class hastopologicalminorquick4test : public quicktest {
public:
    const neighborstype* parentns;
    const neighborstype* childns;
    FP* childfp;
    const AUTCOUNT_t mincnt;

    bool test(VERTEX_t* testseq) override {
        bool resbool = false;
        resbool = graphextendstotopologicalminor(parentns, testseq, childns, childfp, mincnt );
        return resbool;
    }
    hastopologicalminorquick4test( const neighborstype* parentnsin, const neighborstype* childnsin, FP* childfpin, const AUTCOUNT_t mincntin )
        : parentns{parentnsin}, childns{childnsin}, childfp{childfpin}, mincnt {mincntin} {}

};

class hasminorquicktest : public quicktest {
public:
    const neighborstype* parentns;
    const neighborstype* childns;
    FP* childfp;
    const AUTCOUNT_t mincnt;

    bool test(VERTEX_t* testseq) override {
        bool resbool = false;
        resbool = graphextendstominor(parentns, testseq, childns, childfp, mincnt );
        // if (resbool) {
            // for (VERTEX_t i = 0; i < childns->g->dim; ++i) {
                // std::cout << testseq[i] << " ";
            // }
            // std::cout << std::endl;
        // }
        return resbool;
    }
    hasminorquicktest( const neighborstype* parentnsin, const neighborstype* childnsin, FP* childfpin, const AUTCOUNT_t mincntin )
        : parentns{parentnsin}, childns{childnsin}, childfp{childfpin}, mincnt {mincntin} {}

};

static bool hastopologicalminorquickcore(const neighbors& childns, const neighbors& parentns,
                                         std::vector<std::pair<VERTEX_t,VERTEX_t>>& edges, const AUTCOUNT_t mincnt ) {
    FP* fp = startfingerprint(childns,false);
    // takefingerprint(&childns,fp,childns.g->dim,false);
    auto newmincnt = mincnt;
    if (newmincnt == 1) {
        if (embedsgenerousquick(&childns, fp, &parentns, 1))
            return true;
    } else {
        auto eg = embedsgenerouscount(&childns, fp, &parentns);
        if (eg >= newmincnt)
        {
            newmincnt = EMPTY_AUT;
            return true;
        }
        newmincnt -= eg;
    }

    VERTEX_t newdim = childns.g->dim +1;
    if (newdim == EMPTY_VERTEX)
        std::cerr << "Graph too large\n";
    if (newdim > parentns.g->dim)
        return false;
    auto expandedchild = new graphtype(newdim);
    for (VERTEX_t i = 0; i < childns.g->dim; ++i)
        for (VERTEX_t j = 0; j < childns.g->dim; ++j) {
            expandedchild->am->view.write_edge(i,j,childns.g->am->view.get_edge(i,j));
            // expandedchild->am[i*newdim + j] = childns.g->am[i*childns.g->dim + j];
        }
    for (VERTEX_t i = 0; i < newdim; ++i) {
        expandedchild->am->view.clear_edge(i,newdim-1);
        // expandedchild->am[i*newdim + newdim-1] = false;
        // expandedchild->am[(newdim-1)*newdim + i] = false;
    }
    EDGE_t sz = edges.size();
    bool res = false;
    for (EDGE_t i = 0; !res && i < sz; ++i) {
        const auto a = edges[i].first;
        const auto b = edges[i].second;
        edges.erase(edges.begin() + i);
        edges.emplace_back(a, newdim - 1);
        edges.emplace_back(b, newdim - 1);
        expandedchild->am->view.set_edge(a, newdim-1);
        expandedchild->am->view.set_edge(b, newdim-1);
        expandedchild->am->view.clear_edge(a, b);
        // expandedchild->am[a*newdim + newdim - 1] = true;
        // expandedchild->am[(newdim-1)*newdim + a] = true;
        // expandedchild->am[b*newdim + newdim - 1] = true;
        // expandedchild->am[(newdim-1)*newdim + b] = true;
        // expandedchild->am[a*newdim + b] = false;
        // expandedchild->am[b*newdim + a] = false;
        auto expandedchildns = new neighborstype(expandedchild);
        res = res || hastopologicalminorquickcore(*expandedchildns,parentns,edges, newmincnt);
        delete expandedchildns;
        expandedchild->am->view.clear_edge(a, newdim-1);
        expandedchild->am->view.clear_edge(b, newdim-1);
        expandedchild->am->view.set_edge(a, b);
        // expandedchild->am[a*newdim + newdim - 1] = false;
        // expandedchild->am[(newdim-1)*newdim + a] = false;
        // expandedchild->am[b*newdim + newdim - 1] = false;
        // expandedchild->am[(newdim-1)*newdim + b] = false;
        // expandedchild->am[a*newdim + b] = true;
        // expandedchild->am[b*newdim + a] = true;
        edges.pop_back();
        edges.pop_back();
        edges.insert(edges.begin() + static_cast<std::ptrdiff_t>(i), {a,b});
    }
    freefps(fp,childns.dim);
    delete expandedchild;
    return res;

}

bool hastopologicalminorquick( const neighbors* ns1, const neighbors* ns2, const AUTCOUNT_t mincnt ) {
    graphtype* g1 = ns1->g;
    graphtype* g2 = ns2->g;
    VERTEX_t dim1 = ns1->g->dim;
    VERTEX_t dim2 = g2->dim;
    if (dim2 < dim1)
        return false;

    std::vector<std::pair<VERTEX_t,VERTEX_t>> edges {};
    for (VERTEX_t i = 0; i < dim1; ++i) {
        for (VERTEX_t j = i+1; j < dim1; ++j)
            if (g1->am->view.get_edge(i,j))
                edges.emplace_back(i,j);
    }
    return hastopologicalminorquickcore(*ns1, *ns2, edges, mincnt );
}

bool hastopologicalminorquick4( const neighbors* ns1, const neighbors* ns2, const AUTCOUNT_t mincnt ) {
    graphtype* g1 = ns1->g;
    graphtype* g2 = ns2->g;
    VERTEX_t dim1 = ns1->g->dim;
    VERTEX_t dim2 = g2->dim;
    if (dim2 < dim1)
        return false;

    AUTCOUNT_t cnt = 0;
    FP* childfp = startfingerprint(*ns1,false);
    // takefingerprint(ns1,childfp,ns1->g->dim,false);

    auto test = new hastopologicalminorquick4test(ns2,ns1,childfp,mincnt);
    bool resbool = enumsizedsubsetsquick(0,dim1,nullptr,0,dim2,&cnt,mincnt, test);

    freefps(childfp,dim1);
    return resbool;

}

bool hasminorquick( const neighbors* ns1, const neighbors* ns2, const AUTCOUNT_t mincnt ) {
    graphtype* g1 = ns1->g;
    graphtype* g2 = ns2->g;
    VERTEX_t dim1 = ns1->g->dim;
    VERTEX_t dim2 = g2->dim;
    if (dim2 < dim1)
        return false;

    AUTCOUNT_t cnt = 0;
    FP* childfp = startfingerprint(*ns1,false);
    // takefingerprint(ns1,childfp,ns1->g->dim,false);
    auto test = new hasminorquicktest(ns2,ns1, childfp, mincnt);
    bool resbool = enumsizedsubsetsquick(0,dim1,nullptr,0,dim2,&cnt,mincnt, test);
    freefps(childfp,dim1);
    return resbool;
}


static bool hasminor2core( const neighborstype* parentns,
                           const VERTEX_t* partition, const neighborstype* childns, FP* childfp, const AUTCOUNT_t mincnt ) {
    graphtype* parentg = parentns->g;
    graphtype* childg = childns->g;
    VERTEX_t parentdim = parentg->dim;
    VERTEX_t childdim = childg->dim;

    auto minorg = new graphtype(childdim);
    auto minorns = new neighborstype(minorg,false);
    std::vector<graphtype*> subgs {};
    std::vector<neighborstype*> subnss {};
    std::vector<std::vector<VERTEX_t>> subvs {};
    VERTEX_t omit = partition[parentdim];
    bool res = true;
    for (VERTEX_t sub = 0; res && sub < childdim+1; ++sub) {
        if (sub == omit)
            continue;
        auto subg = new graphtype(parentdim);
        subgs.push_back(subg);
        // zerograph(subg);
        std::vector<VERTEX_t> subv {};
        for (VERTEX_t j = 0; j < parentdim; ++j) {
            if (partition[j] == sub)
                subv.push_back(j);
        }
        for (VERTEX_t j = 0; j < subv.size(); ++j) {
            for (VERTEX_t k = j+1; k < subv.size(); ++k) {
                auto a = subv[j];
                auto b = subv[k];
                subg->am->view.write_edge(a,b,parentg->am->view.get_edge(a,b));
                // subg->am[a*parentdim+b] = parentg->am[a*parentdim+b];
                // subg->am[b*parentdim+a] = parentg->am[b*parentdim+a];
            }
        }
        auto subns = new neighborstype(subg);
        subnss.push_back(subns);
        bool connected = true;
        for (VERTEX_t i = 0; connected && i < subv.size(); ++i)
            for (VERTEX_t j = i+1; connected && j < subv.size(); ++j)
                connected = connected && pathsbetweenmin(subg, subns, subv[i], subv[j], 1) > 0;
        res = connected;
        subvs.push_back(subv);
    }

    if (res) {
        for (VERTEX_t s = 0; s < subgs.size(); ++s) {
            for (VERTEX_t t = s+1; t < subgs.size(); ++t) {
                bool found = false;
                for (VERTEX_t i = 0; !found && i < subvs[s].size(); ++i) {
                    for (VERTEX_t j = 0; !found && j < subvs[t].size(); ++j) {
                        found = found || parentg->am->view.get_edge(subvs[s][i],subvs[t][j]);
                        // found = found || parentg->am[subvs[s][i]*parentdim+subvs[t][j]];
                    }
                }
                minorg->am->view.write_edge(s,t,found);
                // minorg->am[s*minorg->dim+t] = found;
                // minorg->am[t*minorg->dim+s] = found;
            }
        }
        minorns->computeneighborslist();
        // res = res && existsgenerousiso(childns,childfp,minorns);
        res = res && embedsgenerous(childns,minorns);
    }
    for (auto ns : subnss)
        delete ns;
    for (auto g : subgs)
        delete g;
    delete minorns;
    delete minorg;
    return res;
}


// algorithm 2, inspired by vast speed improvements in query code HasKnminor in storedprocedures.dat
bool hasminor2( const neighbors* ns1, const neighbors* ns2, const AUTCOUNT_t mincnt ) {
    graphtype* g1 = ns1->g;
    graphtype* g2 = ns2->g;
    VERTEX_t dim1 = ns1->g->dim;
    VERTEX_t dim2 = g2->dim;
    if (dim2 < dim1)
        return false;
    FP* childfp = startfingerprint(*ns1,false);
    // takefingerprint(ns1,childfp,ns1->g->dim,false);
    FP* parentchildfp = new FP;
    parentchildfp->ns = childfp;
    parentchildfp->nscnt = ns1->g->dim;
    parentchildfp->invert = false;
    parentchildfp->parent = nullptr;
    std::vector<VERTEX_t*> part {};
    partitionintoncomponents(g2->dim+1,g1->dim+1,part);
    bool res = false;
    for (VERTEX_t i = 0; !res && i < part.size(); ++i) {
        res = res || hasminor2core( ns2, part[i], ns1, parentchildfp, mincnt );
    }
    freefps(childfp,dim1);
    for (auto p : part)
        delete p;
    delete parentchildfp;
    return res;
}



bool enumsizedsubsetsquicktally(VERTEX_t sizestart, VERTEX_t sizeend, VERTEX_t* seq, VERTEX_t start, VERTEX_t stop, AUTCOUNT_t* cnt, quicktest* test) {
    if (start > stop)
        return false;
    if (sizestart >= sizeend) {
        //for (VERTEX_t i = 0; i < sizeend; ++i) {
        if (test->test(seq)) {
            ++(*cnt);
//            if (*cnt >= mincnt)
//                return true;
        }
        //res->push_back(seq[i]);
        return false;
    }
    // pseudo code:
    //      for each n in [start,stop-1]
    //          call enumsizedsubsets on (s + n), sizestart+1,sizeend, n+1,stop;
    //          call enumsizedsubsets on s, sizestart,sizeend, n+1, stop

    auto newseq = new VERTEX_t[sizestart+1];
    for (VERTEX_t i = 0; i < sizestart; ++i) {
        newseq[i] = seq[i];
    }
    newseq[sizestart] = start;
    if (enumsizedsubsetsquicktally(sizestart + 1, sizeend, newseq, start + 1, stop, cnt, test)) {
        delete[] newseq;
        return true;
    }
    if (enumsizedsubsetsquicktally(sizestart, sizeend, seq, start + 1, stop, cnt, test)) {
        delete[] newseq;
        return true;
    }
    delete[] newseq;
    return false;
}

AUTCOUNT_t embedscount( const neighbors* ns1, FP* fp, const neighbors* ns2) {
    //graphtype* g1 = ns1->g;
    graphtype* g2 = ns2->g;
    VERTEX_t dim1 = ns1->g->dim;
    VERTEX_t dim2 = g2->dim;
    if (dim2 < dim1)
        return false;
    // int numberofsubsets; // = nchoosek(dim2,dim1);
    //int* subsets = (int*)malloc(numberofsubsets*dim1*sizeof(int));
    //std::vector<int> subsets {};
    //enumsizedsubsets(0,dim1,nullptr,0,dim2,&subsets);
    //numberofsubsets = subsets.size()/dim1;
    /*if (numberofsubsets*dim1 != subsets.size()) {
        std::cout << "Counting error in 'embeds': "<< numberofsubsets << " != "<<subsets.size()<< "\n";
        return false;
    }*/

    AUTCOUNT_t cnt = 0;
    auto gtemp = new graphtype(dim1);
    auto test = new embedsinducedquicktest(gtemp,g2,ns1,fp,dim1,dim2);

    enumsizedsubsetsquicktally(0,dim1,nullptr,0,dim2,&cnt,test);

    // note this code obviously might be much faster
    // when instead simply checking iso for the identity map
    // (that is, allowing the subsets above to be a larger set
    // that contains rearrangements of things already in the set)
    //nstemp->computeneighborslist();

    delete gtemp;
    delete test;

    //free(subsets);
    return cnt;
}


int embedsgenerouscount( const neighbors* ns1, FP* fp, const neighbors* ns2) {
    //graphtype* g1 = ns1->g;
    graphtype* g2 = ns2->g;
    VERTEX_t dim1 = ns1->g->dim;
    VERTEX_t dim2 = g2->dim;
    if (dim2 < dim1)
        return false;
    // int numberofsubsets; // = nchoosek(dim2,dim1);
    //int* subsets = (int*)malloc(numberofsubsets*dim1*sizeof(int));
    //std::vector<int> subsets {};
    //enumsizedsubsets(0,dim1,nullptr,0,dim2,&subsets);
    //numberofsubsets = subsets.size()/dim1;
    /*if (numberofsubsets*dim1 != subsets.size()) {
        std::cout << "Counting error in 'embeds': "<< numberofsubsets << " != "<<subsets.size()<< "\n";
        return false;
    }*/

    AUTCOUNT_t cnt = 0;
    auto gtemp = new graphtype(dim1);
    auto test = new embedsgenerousquicktest(gtemp,g2,ns1,fp,dim1,dim2);

    enumsizedsubsetsquicktally(0,dim1,nullptr,0,dim2,&cnt,test);

    // note this code obviously might be much faster
    // when instead simply checking iso for the identity map
    // (that is, allowing the subsets above to be a larger set
    // that contains rearrangements of things already in the set)
    //nstemp->computeneighborslist();

    delete gtemp;
    delete test;

    //free(subsets);
    return cnt;
}


class kconnectedtest : public quicktest {
public:
    graphtype* gtemp;
    neighborstype* nstemp;
    const VERTEX_t seqsize;

    // Reusable scratch buffers (allocated once in constructor, zero allocs per test!)
    size_t num_words;
    uint64_t last_word_mask;
    mutable std::vector<uint64_t> active;
    mutable std::vector<uint64_t> visited;
    mutable std::vector<uint64_t> frontier;
    mutable std::vector<uint64_t> next_frontier;

    kconnectedtest(graphtype* gtempin, neighborstype* nsin, const VERTEX_t seqsizein)
        : gtemp{gtempin},
          nstemp{nsin},
          seqsize{seqsizein},
          num_words((static_cast<size_t>(gtempin->dim) + 63) / 64),
          last_word_mask((gtempin->dim == 0) ? 0ULL
                         : ((gtempin->dim & 63) == 0 ? ~0ULL : ((1ULL << (gtempin->dim & 63)) - 1))),
          active(num_words, 0ULL),
          visited(num_words, 0ULL),
          frontier(num_words, 0ULL),
          next_frontier(num_words, 0ULL) {}

     // Returns TRUE if G \ cut_bits is DISCONNECTED (a witness that G is NOT k-connected)
    bool test_bits(const uint64_t* __restrict cut_bits) const override {
        const VERTEX_t dim = gtemp->dim;
        if (dim <= seqsize + 1) {
            return false; // 0 or 1 remaining vertices is trivially connected (NOT disconnected)
        }

        const size_t words_per_row = gtemp->am->view.words_per_row;
        const uint64_t* __restrict adj = gtemp->am->view.data;

        size_t total_active = 0;
        VERTEX_t seed = dim;

        for (size_t w = 0; w < num_words; ++w) {
            uint64_t mask = (w == num_words - 1) ? last_word_mask : ~0ULL;
            uint64_t act = (~cut_bits[w]) & mask;
            active[w] = act;
            visited[w] = 0ULL;
            frontier[w] = 0ULL;

            if (act != 0) {
                if (seed == dim) {
                    seed = static_cast<VERTEX_t>((w << 6) + std::countr_zero(act));
                }
                total_active += static_cast<size_t>(std::popcount(act));
            }
        }

        if (total_active <= 1) {
            return false; // Connected
        }

        visited[seed >> 6] = 1ULL << (seed & 63);
        frontier[seed >> 6] = 1ULL << (seed & 63);
        size_t reached = 1;

        while (true) {
            std::fill(next_frontier.begin(), next_frontier.end(), 0ULL);
            bool any_next = false;

            for (size_t w = 0; w < num_words; ++w) {
                uint64_t fword = frontier[w];
                while (fword != 0) {
                    const VERTEX_t u = static_cast<VERTEX_t>((w << 6) + std::countr_zero(fword));
                    const uint64_t* __restrict row = adj + static_cast<size_t>(u) * words_per_row;

                    for (size_t nw = 0; nw < num_words; ++nw) {
                        uint64_t unvisited_active = active[nw] & ~visited[nw];
                        uint64_t newly_reached = row[nw] & unvisited_active;
                        if (newly_reached != 0) {
                            visited[nw] |= newly_reached;
                            next_frontier[nw] |= newly_reached;
                            reached += static_cast<size_t>(std::popcount(newly_reached));
                            any_next = true;
                        }
                    }
                    fword &= (fword - 1);
                }
            }

            if (reached == total_active) {
                return false; // All active vertices reached -> Connected
            }
            if (!any_next) {
                return true;  // Frontier stalled early -> DISCONNECTED!
            }
            frontier.swap(next_frontier);
        }
    }

};





/*
class kconnectedtest : public quicktest {
public:
    graphtype* gtemp;
    neighborstype* nstemp;
    const VERTEX_t seqsize;
    bool test(VERTEX_t* testseq) {
        VERTEX_t dim = gtemp->dim;
        bool* subsetv = (bool*)malloc(dim*sizeof(bool));
        // memset(subsetv,true,dim*sizeof(bool));
        for (VERTEX_t i = 0; i < dim; ++i) {
            subsetv[i] = true;
        }
        VERTEX_t idx = 0;
        if (seqsize > 0)
            subsetv[testseq[idx++]] = false;
        while (idx < seqsize) {
            subsetv[testseq[idx]] = false;
            ++idx;
        }
        VERTEX_t dim2 = dim - seqsize;
        auto gptr = new graphtype(dim2);
        VERTEX_t offseti = 0;
        VERTEX_t offsetj = 0;
        for (VERTEX_t i = 0; i < dim2; ++i) {
            while (!subsetv[offseti])
                ++offseti;
            if (offseti < dim) {
                offsetj = offseti + 1;
                for (VERTEX_t j = i+1; j < dim2; ++j) {
                    while (!subsetv[offsetj])
                        ++offsetj;
                    if (offsetj < dim) {
                        gptr->am->view.write_edge(i,j,gtemp->am->view.get_edge(offseti,offsetj));
                        // gptr->am[i*dim2 + j] = gtemp->am[offseti*dim + offsetj];
                        // gptr->am[j*dim2 + i] = gtemp->am[offsetj*dim + offseti];
                    }
                    ++offsetj;
                }
            }
            ++offseti;
        }
        bool resbool;
        auto nsptr = new neighbors(gptr);
        // osadjacencymatrix(std::cout, gtemp);
        // osadjacencymatrix(std::cout, gptr);
        auto c = connectedcount(gptr,nsptr,2);
        free(nsptr);
        free(gptr);
        delete subsetv;
        return (c > 1 ? false : true);
    }
    kconnectedtest( graphtype* gtempin, neighborstype* nsin, const VERTEX_t seqsizein)
        : gtemp{gtempin},  nstemp{nsin}, seqsize{seqsizein} {}

};

*/

class ledgeconnectedtest : public quicktest {
public:
    graphtype* gtemp;
    neighborstype* nstemp;
    std::vector<std::pair<VERTEX_t,VERTEX_t>> edges;
    const VERTEX_t seqsize;
    bool test(VERTEX_t* testseq) {
        const EDGE_t edgecnt = edges.size();
        bool* subsetv = (bool*)malloc(edgecnt*sizeof(bool));
        // memset(subsetv,true,edgecnt*sizeof(bool));
        for (EDGE_t i = 0; i < edgecnt; ++i) {
            subsetv[i] = true;
        }
        VERTEX_t idx = 0;
        if (seqsize > 0)
            subsetv[testseq[idx++]] = false;
        while (idx < seqsize) {
            subsetv[testseq[idx]] = false;
            ++idx;
        }

        VERTEX_t dim = gtemp->dim;
        auto gptr = new graphtype(dim);
        for (EDGE_t i = 0; i < edgecnt; ++i) {
            VERTEX_t v1 = edges[i].first;
            VERTEX_t v2 = edges[i].second;
            // EDGE_t offset1 = v1*dim + v2;
            // EDGE_t offset2 = v2*dim + v1;
            gptr->am->view.write_edge(v1,v2,subsetv[i]);
            // gptr->am[offset1] = subsetv[i];
            // gptr->am[offset2] = subsetv[i];
        }

        auto nsptr = new neighbors(gptr);
        // osadjacencymatrix(std::cout, gtemp);
        // osadjacencymatrix(std::cout, gptr);
        auto c = connectedcount(gptr,nsptr,2);
        free(nsptr);
        free(gptr);
        delete subsetv;
        return (c > 1 ? false : true);
    }
    ledgeconnectedtest( graphtype* gtempin, neighborstype* nstempin,
        std::vector<std::pair<VERTEX_t,VERTEX_t>>& edgesin,
        const VERTEX_t seqsizein)
        : gtemp{gtempin},  nstemp{nstempin}, edges{edgesin}, seqsize{seqsizein} {}

};

static void osfingerprintrecurse( std::ostream &os, const neighbors* ns, const FP* fps, const VERTEX_t fpscnt, const uint8_t& depth ) {
    for (VERTEX_t i = 0; i < depth; ++i) {
        os << "   ";
    }
    os << "fpscnt == " << fpscnt << ": \n";
    for (VERTEX_t n = 0; n < fpscnt; ++n) {
        for (VERTEX_t i = 0; i < depth+1; ++i) {
            os << "   ";
        }
        os << "{v, deg v} == {" << fps[n].v << ", " << ns->degrees[fps[n].v] << "}\n";
        osfingerprintrecurse( os, ns, fps[n].ns, fps[n].nscnt,depth+1 );
        if (fps[n].nscnt == 0) {
            for (size_t i = 0; i < depth+1; ++i) {
                os << "   ";
            }
            FP* parent = fps[n].parent;
            //std::cout << "Total walk by degrees: <" << ns.degrees[fps[n].v] << ", ";
            while (parent != nullptr) {
                //std::cout << ns.degrees[parent->v] << ", ";
                parent = ((*parent).parent);
            }
            //std::cout << "\b\b>, ";
            parent = fps[n].parent;
            //std::cout << " and by vertices: <" << fps[n].v << ", ";
            while (parent != nullptr) {
                //std::cout << parent->v << ", ";
                parent = (*parent).parent;
            }
            //std::cout << "\b\b>\n";
        }
    }
    //for (VERTEX_t i = 0; i < depth; ++i) {
    //    os << "   ";
    //}
    //os << "end fpscnt == " << fpscnt << "\n";
}

static void osfingerprintrecurseminimal( std::ostream &os, const neighbors* ns, const FP* fps, const VERTEX_t fpscnt, const std::vector<VERTEX_t>& path ) {
    std::vector<VERTEX_t> tmppath {};
    for (VERTEX_t n = 0; n < fpscnt; ++n) {
        tmppath.clear();
        for (VERTEX_t j = 0; j < path.size(); ++j) {
            tmppath.push_back(path[j]);
        }
        tmppath.push_back(fps[n].v);
        osfingerprintrecurseminimal(os, ns, fps[n].ns, fps[n].nscnt,tmppath);
        if (fps[n].nscnt == 0) {
            for (VERTEX_t i = 0; i < tmppath.size(); ++i) {
                os << ns->degrees[tmppath[i]] << " ";
            }
            os << "\n";
        }
    }
}

void osfingerprint( std::ostream &os, const neighbors* ns, const FP* fps, const VERTEX_t fpscnt ) {
    osfingerprintrecurse( os, ns, fps, fpscnt, 0 );
    os << "\n";
}

void osfingerprintminimal( std::ostream &os, const neighbors* ns, const FP* fps, const VERTEX_t fpscnt ) {
    std::vector<VERTEX_t> nullpath {};
    osfingerprintrecurseminimal( os, ns, fps, fpscnt, nullpath );
}

void osadjacencymatrix( std::ostream &os, const graphtype* g ) {
    auto labelssize = new size_t[g->dim];
    size_t maxlabelsize = 0;
    bool labels = g->vertexlabels.size() == g->dim;
    if (labels) {
        for (int n = 0; n < g->dim; ++n) {
            labelssize[n] = g->vertexlabels[n].size();
            maxlabelsize = maxlabelsize >= labelssize[n] ? maxlabelsize : labelssize[n];
        }
        os << " ";
        for (int n = 0; n < maxlabelsize; ++n) {
            os << " ";
        }
        for (int n = 0; n < g->dim; ++n) {
            os << g->vertexlabels[n] << " ";
        }
        os << "\n";
    }
    for (VERTEX_t n = 0; n < g->dim; ++n ) {
        if (labels) {
            os << g->vertexlabels[n] << " ";
            for (VERTEX_t j = 0; maxlabelsize >= labelssize[n] && j < maxlabelsize - labelssize[n]; ++j)
                os << " ";
        }
        for (VERTEX_t i = 0; i < g->dim; ++i) {
            char truechar = '1';
            char falsechar = '0';
            if (g->am->view.get_edge(n,i))
                os << truechar << " ";
            else
                os << falsechar << " ";
            //os << g->adjacencymatrix[n*g->dim + i] << " ";
            if (labels)
                for (VERTEX_t j = 0; j < labelssize[i]-1; ++j)
                    os << " ";
        }
        os << "\n";
    }
    delete[] labelssize;
}

void osneighbors( std::ostream &os, const neighborstype* ns ) {
    bool labels = ns->g->vertexlabels.size()==ns->g->dim;
    auto labelssize = new size_t[ns->g->dim];
    size_t maxlabelsize = 0;
    if (labels) {
        for (VERTEX_t n = 0; n < ns->g->dim; ++n) {
            labelssize[n] = ns->g->vertexlabels[n].size();
            maxlabelsize = maxlabelsize >= labelssize[n] ? maxlabelsize : labelssize[n];
        }
    }
    for (VERTEX_t n = 0; n < ns->g->dim; ++n ) {
        os << "ns.degrees[";
        if (labels) {
            os << ns->g->vertexlabels[n];
        }
        else {
            os << n;
        }
        if (labels) {
            for (VERTEX_t i = 0; maxlabelsize >= labelssize[n] && i < maxlabelsize - labelssize[n]; ++i )
                os << " ";
        }
        os <<"] == "<<ns->degrees[n]<<": ";
        for (VERTEX_t i = 0; i < ns->degrees[n]; ++i) {
            if (labels) {
                os << ns->g->vertexlabels[ns->neighborslist[n*ns->g->dim + i]];
            } else {
                os << ns->neighborslist[n*ns->g->dim + i];
            }
            os << ", ";
        }
        os << "\b\b\n";
    }

/*
    for (int n = 0; n < ns->g->dim; ++n ) {
        os << "ns.degrees["<<n<<"] == "<<ns->degrees[n]<<" (non-neighbors): ";
        for (VERTEX_t i = 0; i < ns->g->dim - ns->degrees[n] - 1; ++i) {
            os << ns->nonneighborslist[n*ns->g->dim + i] << ", " ;
        }
        os << "\b\b\n";
    }*/
    delete[] labelssize;
}

void osedges( std::ostream &os, const graphtype* g) {
    auto labelssize = new size_t[g->dim];
    size_t maxlabelsize = 0;
    bool labels = g->vertexlabels.size() == g->dim;
    if (labels) {
        for (VERTEX_t n = 0; n < g->dim; ++n) {
            labelssize[n] = g->vertexlabels[n].size();
            maxlabelsize = maxlabelsize >= labelssize[n] ? maxlabelsize : labelssize[n];
        }
        if (g->am == nullptr) {
            return;
        }
    }
    bool found = false;
    for (VERTEX_t i = 0; i < g->dim-1; ++i) {
        for (VERTEX_t j = i+1; j < g->dim; ++j) {
            if (g->am->view.get_edge(i,j)) {
                found = true;
                os << "[";
                if (labels)
                    os << g->vertexlabels[i]<<","<<g->vertexlabels[j];
                else
                    os << i << "," << j;
                os << "], ";
            }
        }
        if (found) {
            os << "\b\b\n";
            found = false;
        }
    }
    delete[] labelssize;
}

static void oscolumnsinternal( const size_t colcnt, std::ostream &os, const std::vector<std::vector<std::string>>& cols)
{
    std::vector<size_t> colwidth;
    colwidth.resize(colcnt);
    size_t rowcnt = 0;
    for (size_t i = 0; i < colcnt; ++i)
    {
        rowcnt = std::max(rowcnt,cols[i].size());
        colwidth[i] = 0;
        for (auto s : cols[i])
        {
            auto width = s.length();
            // for (auto c : s)
                // if (c == '\b')
                    // width = std::max(width,size_t(1)) - 1;
            colwidth[i] = std::max( colwidth[i], width );
        }
    }
    std::vector<std::string> rows {};
    rows.resize(rowcnt);
    for (size_t i = 0; i < rowcnt; ++i)
    {
        rows[i] = "";
        for (size_t j = 0; j < colcnt; ++j)
        {
            if (cols[j].size() > i)
            {
                rows[i] += cols[j][i];

                for (size_t k = 0; k + cols[j][i].length() < colwidth[j]; ++k)
                    rows[i] += " ";
            } else
            {
                for (size_t k = 0; k < colwidth[j]; ++k)
                    rows[i] += " ";
            }
            if (j + 1 < colcnt)
                rows[i] += "  | ";
        }
    }

    for (size_t i = 0; i < rowcnt; ++i)
    {
        os << rows[i] << "\n";
    }
}

void oscolumns( const size_t colcnt, std::ostream &os, const std::vector<std::string>& cols)
{
    std::vector<std::vector<std::string>> newcols;
    newcols.resize(colcnt);
    for (size_t i = 0; i < colcnt; ++i)
    {
        std::string s = cols[i];
        std::string line {};
        for (auto c : s)
        {
            if (c == '\n')
            {
                newcols[i].push_back(line);
                line.clear();
            } else
            {
                if (c == '\b')
                {
                    if (line.length() > 0)
                        line.resize(line.length()-1);
                } else
                    line.push_back(c);
            }
        }
        if (line.size() > 0)
        {
            newcols[i].push_back(line);
            line.clear();
        }
    }
    oscolumnsinternal( colcnt, os, newcols);
}


void osamedgesneighbors( std::ostream &os, const graphtype* g, const neighborstype* ns )
{
    std::ostringstream ossam;
    std::ostringstream ossedges;
    std::ostringstream ossneighbors;
    osadjacencymatrix(ossam,g);
    osedges(ossedges,g);
    osneighbors(ossneighbors,ns);
    std::vector<std::string> rows {};
    rows.push_back(ossam.str());
    rows.push_back(ossedges.str());
    rows.push_back(ossneighbors.str());
    oscolumns(3,os, rows);
}


void osgraphmorphisms( std::ostream &os, const graphtype* g1, const graphtype* g2, const std::vector<graphmorphism>* maps ) {
    auto labelssize1 = new size_t[g1->dim];
    size_t maxlabelsize1 = 0;
    bool labels1 = g1->vertexlabels.size() == g1->dim;
    if (labels1) {
        for (VERTEX_t n = 0; n < g1->dim; ++n) {
            labelssize1[n] = g1->vertexlabels[n].size();
            maxlabelsize1 = maxlabelsize1 >= labelssize1[n] ? maxlabelsize1 : labelssize1[n];
        }
        if (g1->am == nullptr) {
            delete[] labelssize1;
            return;
        }
    }
    auto labelssize2 = new size_t[g2->dim];
    size_t maxlabelsize2 = 0;
    bool labels2 = g2->vertexlabels.size() == g2->dim;
    if (labels2) {
        for (VERTEX_t n = 0; n < g2->dim; ++n) {
            labelssize2[n] = g2->vertexlabels[n].size();
            maxlabelsize2 = maxlabelsize2 >= labelssize2[n] ? maxlabelsize2 : labelssize2[n];
        }
        if (g2->am == nullptr) {
            delete[] labelssize1;
            delete[] labelssize2;
            return;
        }
    }
    for (size_t n = 0; n < maps->size(); ++n) {
        os << "Map number " << n+1 << " of " << maps->size() << ":\n";
        for (size_t i = 0; i < (*maps)[n].size(); ++i) {
            if (labels1)
                os << g1->vertexlabels[(*maps)[n][i].first];
            else
                os << (*maps)[n][i].first;
            os << " maps to ";
            if (labels2)
                os << g2->vertexlabels[(*maps)[n][i].second];
            else
                os << (*maps)[n][i].second;
            os << "\n";
        }
    }
    delete[] labelssize1;
    delete[] labelssize2;
}

void osmachinereadablegraph(std::ostream &os, graphtype* g) {
    if (g->vertexlabels.size() != g->dim) {
        char ch = 'a';
        WORKSPACEINDEX_t idx = 1;
        for (VERTEX_t i = 0; i < g->dim; ++i) {
            if (idx == 1)
                g->vertexlabels.push_back( std::string{ ch++ });
            else
                g->vertexlabels.push_back(std::string{ch++} + std::to_string(idx));
            if (ch == 'z') {
                idx++;
                ch = 'a';
            }
        }
    }
    for (auto l : g->vertexlabels) {
        os << l << " ";
    }
    os << "END\n";
    for (VERTEX_t i = 0; i < g->dim-1; ++i) {
        bool emptyline = true;
        for (VERTEX_t j = i+1; j < g->dim; ++j) {
            if (g->am->view.get_edge(i,j)) {
                os << g->vertexlabels[i] << g->vertexlabels[j] << " ";
                emptyline = false;
            }
        }
        if (!emptyline)
            os << "\n";
    }
    os << "END\n";
};

void zerograph(graphtype* g) {
    for (VERTEX_t i = 0; i < g->dim; ++i)
        for (VERTEX_t j = 0; j < g->dim; ++j)
            g->am->view.clear_edge(i,j);
}



graphtype* cyclegraph( const VERTEX_t dim ) {
    auto res = new graphtype(dim);
    if (dim > 2) {
        for (VERTEX_t i = 0; i < dim-1; ++i) {
            res->am->view.set_edge(i,i+1);
        }
        res->am->view.set_edge(0,dim-1);
    }
    return res;
}


VERTEX_t connectedcount(graphtype *g, neighborstype *ns, const VERTEX_t breaksize) {
    VERTEX_t dim = g->dim;
    if (dim == 0)
        return 0;

    auto visited = (VERTEX_t*)malloc(dim*sizeof(VERTEX_t));

    for (VERTEX_t i = 0; i < dim; ++i)
    {
        visited[i] = EMPTY_VERTEX;
    }

    visited[0] = 0;
    VERTEX_t res = 1;
    bool allvisited = false;
    while (!allvisited)
    {
        bool changed = false;
        for (VERTEX_t i = 0; i < dim; ++i)
        {
            if (visited[i] != EMPTY_VERTEX)
            {
                for (VERTEX_t j = 0; j < ns->degrees[i]; ++j)
                {
                    VERTEX_t nextv = ns->neighborslist[i*dim+j];
                    // loop = if a neighbor of vertex i is found in visited
                    // and that neighbor is not the origin of vertex i

                    if (visited[nextv] == EMPTY_VERTEX)
                    {
                        visited[nextv] = i;
                        changed = true;
                    }
                }
            }
        }
        if (!changed) {
            allvisited = true;
            VERTEX_t firstunvisited = 0;
            while( allvisited && (firstunvisited < dim))
            {
                allvisited = allvisited && (visited[firstunvisited] != EMPTY_VERTEX);
                ++firstunvisited;
            }
            if (allvisited)
            {
                free (visited);
                return res;
            }
            res++;
            if (breaksize != EMPTY_VERTEX && res >= breaksize)
            {
                free (visited);
                return res;
            }
            visited[firstunvisited-1] = firstunvisited-1;
            changed = true;
        }
    }
    return res;
}

VERTEX_t connectedsubsetcount(graphtype *g, neighborstype *ns, bool* vertices, const VERTEX_t breaksize) {
    VERTEX_t dim = g->dim;
    if (dim == 0)
        return 0;

    auto visited = (VERTEX_t*)malloc(dim*sizeof(VERTEX_t));

    // memset(visited, -1, dim*sizeof(int)); // to test... as a replacement for the next four lines
    for (VERTEX_t i = 0; i < dim; ++i)
    {
        visited[i] = EMPTY_VERTEX;
    }

    VERTEX_t first = 0;
    while (!vertices[first] && first < dim)
        ++first;

    visited[first] = first;
    VERTEX_t res = 1;
    bool allvisited = false;
    while (!allvisited)
    {
        bool changed = false;
        for ( VERTEX_t i = 0; i < dim; ++i)
        {
            if (!vertices[i])
                continue;
            if (visited[i] != EMPTY_VERTEX)
            {
                VERTEX_t j = 0;
                while (j < ns->degrees[i])
                {
                    while (!vertices[ns->neighborslist[i*dim+j]] && j < ns->degrees[i])
                        ++j;
                    // for (VERTEX_t j = 0; j < ns->degrees[i]; ++j)
                    // {
                    if (j < ns->degrees[i])
                    {
                        VERTEX_t nextv = ns->neighborslist[i*dim+j];
                        // loop = if a neighbor of vertex i is found in visited
                        // and that neighbor is not the origin of vertex i
                        if (visited[nextv] == EMPTY_VERTEX)
                        {
                            visited[nextv] = i;
                            changed = true;
                        }
                    }
                    ++j;
                }
            }
        }
        if (!changed) {
            allvisited = true;
            VERTEX_t firstunvisited = first;
            VERTEX_t lastfirstunvisited = first;
            while( allvisited && (firstunvisited < dim))
            {
                allvisited = allvisited && (visited[firstunvisited] != EMPTY_VERTEX);
                lastfirstunvisited = firstunvisited++;
                while (!vertices[firstunvisited] && firstunvisited < dim)
                    ++firstunvisited;
            }
            if (allvisited)
            {
                free (visited);
                return res;
            }
            res++;
            if (breaksize != EMPTY_VERTEX && res >= breaksize)
            {
                free (visited);
                return res;
            }
            visited[lastfirstunvisited] = lastfirstunvisited;
            changed = true;
        }
    }
    return res;
}

bool kconnectedfn(graphtype* g, neighborstype* ns, const VERTEX_t k)
{
    // Diestel p. 12: G is k-connected iff |G| > k and removing fewer than k vertices never disconnects G
    if (!g || g->dim <= k) {
        return false;
    }

    const VERTEX_t dim = g->dim;

    for (VERTEX_t i = 0; i < k; ++i) {
        size_t cnt = 0;
        kconnectedtest test(g, ns, i); // Stack-allocated

        if (dim <= 64) {
            // Fast single-register path (Gosper's hack)
            // Note: pass &cut_mask into test.test_bits(&cut_mask)
            enumsizedsubsets64(i, dim, &cnt, 1, &test);
        } else {
            // Multi-word bit-packed path for graphs > 64 vertices
            std::vector<uint64_t> subset_bits((static_cast<size_t>(dim) + 63) / 64, 0ULL);
            enumsizedsubsetsquick_bits(0, i, subset_bits.data(), 0, dim, &cnt, 1, &test);
        }

        // If `test` counts disconnecting cuts (mincnt = 1), any cnt > 0 means G is NOT k-connected
        if (cnt > 0) {
            return false;
        }
    }

    return true;
}


bool ledgeconnectedfn( graphtype* g, neighborstype* ns, const VERTEX_t l ) {
// Diestel p. 12

    std::vector<std::pair<VERTEX_t, VERTEX_t>> edges {};
    VERTEX_t dim = g->dim;
    for (VERTEX_t i = 0; i+1 < dim; ++i)
        for (VERTEX_t j = i+1; j < dim; ++j)
            if (g->am->view.get_edge(i,j))
                edges.emplace_back(i, j);

    bool res = true;

    for (VERTEX_t i = 0; res && i < l; ++i) {
        AUTCOUNT_t cnt = 0;
        auto test = new ledgeconnectedtest(g,ns,edges, i);
        auto c = nchoosek(edges.size(),i);
        res = res && enumsizedsubsetsquick(0,i,nullptr, 0,edges.size(),&cnt,c, test);
        delete test;
    }

    return res;

}


void copygraph(const graphtype* g1, graphtype* g2) {
    if (!g1 || !g2 || g1->dim != g2->dim) {
        std::cout << "Mismatched dimensions in copygraph\n";
        return;
    }

    const size_t dim = static_cast<size_t>(g1->dim);
    if (dim == 0) {
        return;
    }

    const auto& v1 = g1->am->view;
    auto& v2 = g2->am->view;

    const size_t wpr1 = v1.words_per_row;
    const size_t wpr2 = v2.words_per_row;
    const uint64_t* __restrict src = v1.data;
    uint64_t* __restrict dst = v2.data;

    if (wpr1 == wpr2) {
        // Fast path: identical row stride -> single contiguous memory block copy
        std::copy_n(src, dim * wpr1, dst);
    } else {
        // Fallback if row strides differ: copy row-by-row using the shared word width
        const size_t copy_words = std::min(wpr1, wpr2);
        for (size_t r = 0; r < dim; ++r) {
            std::copy_n(src + r * wpr1, copy_words, dst + r * wpr2);
            if (wpr2 > copy_words) {
                std::fill_n(dst + r * wpr2 + copy_words, wpr2 - copy_words, 0ULL);
            }
        }
    }
}


graphtype* findedgesgivenvertexset( graphtype* g, std::vector<VERTEX_t> vs)
{
    auto subg = new graphtype(g->dim);
    memset(subg->am,false,subg->dim*subg->dim*sizeof(bool));
    for (VERTEX_t i = 0; i < vs.size(); i++ )
        for (VERTEX_t j = i+1; j < vs.size(); ++j)
        {
            auto b = g->am->view.get_edge(vs[i],vs[j]);
            subg->am->view.write_edge(vs[i],vs[j],b);
            // subg->am[vs[i]*subg->dim+vs[j]] = b;
            // subg->am[vs[j]*subg->dim+vs[i]] = b;
        }
    return subg;
}

graphtype* findedgesgivenedgeset( graphtype* g, std::vector<std::pair<VERTEX_t,VERTEX_t>> es)
{
    auto subg = new graphtype(g->dim);
    memset(subg->am,false,subg->dim*subg->dim*sizeof(bool));
    for (EDGE_t i = 0; i < es.size(); i++ )
    {
        subg->am->view.set_edge(es[i].first,es[i].second);
        // subg->am[es[i].first*subg->dim+es[i].second] = true;
        // subg->am[es[i].second*subg->dim+es[i].first] = true;
    }
    return subg;
}


size_t pathsbetweencount( graphtype* g, neighborstype* ns, const VERTEX_t v1, const VERTEX_t v2) {
    if (v1 == v2)
        return 1;
    auto g2 = new graphtype(g->dim);
    //copygraph( g, g2 );
    AUTCOUNT_t res = 0;
    for (VERTEX_t i = 0; i < ns->degrees[v1]; ++i) {
        copygraph( g, g2 );
        VERTEX_t v = ns->neighborslist[v1*g->dim + i];
        for (VERTEX_t j = 0; j < ns->degrees[v1]; ++j)
        {
            VERTEX_t v3 = ns->neighborslist[v1*g->dim + j];
            g2->am->view.clear_edge(v1,v3);
            // g2->am[v1*g->dim + v3] = false;
            // g2->am[v3*g->dim + v1] = false;
        }
        const auto ns2 = new neighborstype(g2);
        res += pathsbetweencount(g2,ns2, v,v2);
        delete ns2;
    }
    delete g2;
    return res;
}

size_t pathsbetweenmin( graphtype* g, neighborstype* ns, VERTEX_t v1, VERTEX_t v2, const size_t min) {
    if (v1 == v2 || min <= 0)
        return 1;
    auto g2 = new graphtype(g->dim);
    //copygraph( g, g2 );
    bool res = false;
    for (VERTEX_t i = 0; i < ns->degrees[v1]; ++i) {
        copygraph( g, g2 );
        VERTEX_t v = ns->neighborslist[v1*g->dim + i];
        for (VERTEX_t j = 0; j < ns->degrees[v1]; ++j)
        {
            VERTEX_t v3 = ns->neighborslist[v1*g->dim + j];
            g2->am->view.clear_edge(v1,v3);
            // g2->am[v1*g->dim + v3] = false;
            // g2->am[v3*g->dim + v1] = false;
        }
        auto ns2 = new neighborstype(g2);
        res += pathsbetweenmin(g2,ns2, v,v2, min) ? true : false;
        delete ns2;
        if (res >= min)
            break;
    }
    delete g2;
    return res;
}

/*
void pathsbetweentuplesinternal( graphtype* g, neighborstype* ns, VERTEX_t v1, VERTEX_t v2, std::vector<VERTEX_t> existingpath, std::vector<std::vector<VERTEX_t>>& out )
{
    if (v1 == v2)
    {
        out.push_back(existingpath);
        return;
    }
    auto g2 = new graphtype(g->dim);
    copygraph( g, g2 );
    // int res = 0;
    for (VERTEX_t j = 0; j < ns->degrees[v2]; ++j)
    {
        VERTEX_t v3 = ns->neighborslist[v2*g->dim + j];
        g2->am->view.clear_edge(v2,v3);
        // g2->am[v2*g->dim + v3] = false;
        // g2->am[v3*g->dim + v2] = false;
    }
    auto ns2 = new neighborstype(g2);

    for (VERTEX_t i = 0; i < ns->degrees[v2]; ++i) {
        // copygraph( g, g2 );
        VERTEX_t v = ns->neighborslist[v2*g->dim + i];
        // existingpath.insert(existingpath.begin(),v);

        existingpath.push_back(v);
        // g2->adjacencymatrix[v2*g->dim + v] = false;
        // g2->adjacencymatrix[v*g->dim + v2] = false;
        // auto ns2 = new neighborstype(g2);
        pathsbetweentuplesinternal(g2,ns2, v1,v,existingpath, out);
        existingpath.resize(existingpath.size()-1);
        // .erase(existingpath.begin(),existingpath.begin()+1);
    }
    delete ns2;
    delete g2;
}
*/

#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

void pathsbetweentuples_bits_rec(const uint64_t* __restrict adj,
                                  size_t words_per_row,
                                  VERTEX_t target,
                                  VERTEX_t curr,
                                  uint64_t* __restrict visited_bits,
                                  std::vector<VERTEX_t>& existingpath,
                                  std::vector<std::vector<VERTEX_t>>& out)
{
    if (curr == target) {
        out.push_back(existingpath);
        return;
    }

    const uint64_t* __restrict row = adj + static_cast<size_t>(curr) * words_per_row;

    for (size_t w = 0; w < words_per_row; ++w) {
        // Mask out already-visited vertices 64 at a time
        uint64_t unvisited_neighbors = row[w] & ~visited_bits[w];
        const size_t base = w << 6;

        while (unvisited_neighbors != 0) {
            const VERTEX_t next_v = static_cast<VERTEX_t>(base + std::countr_zero(unvisited_neighbors));
            const uint64_t next_mask = 1ULL << (next_v & 63);

            // Mark `next_v` visited and append to path
            visited_bits[w] |= next_mask;
            existingpath.push_back(next_v);

            pathsbetweentuples_bits_rec(adj, words_per_row, target, next_v, visited_bits, existingpath, out);

            // Backtrack: restore path and unmark `next_v`
            existingpath.pop_back();
            visited_bits[w] &= ~next_mask;

            unvisited_neighbors &= (unvisited_neighbors - 1);
        }
    }
}

// Entry-point wrapper matching your existing signature (preserves reverse path order from v2 -> v1)
void pathsbetweentuplesinternal(const graphtype* g,
                                const neighborstype* /*ns*/,
                                VERTEX_t v1,
                                VERTEX_t v2,
                                std::vector<VERTEX_t>& existingpath,
                                std::vector<std::vector<VERTEX_t>>& out)
{
    if (!g || g->dim == 0) {
        return;
    }
    if (v1 == v2) {
        out.push_back(existingpath);
        return;
    }

    const size_t words_per_row = g->am->view.words_per_row;
    std::vector<uint64_t> visited_bits(words_per_row, 0ULL);

    // Mark starting vertex `v2` (and any vertices already in `existingpath`) as visited
    visited_bits[v2 >> 6] |= (1ULL << (v2 & 63));
    for (VERTEX_t v : existingpath) {
        visited_bits[v >> 6] |= (1ULL << (v & 63));
    }

    pathsbetweentuples_bits_rec(g->am->view.data, words_per_row, v1, v2, visited_bits.data(), existingpath, out);
}


void pathbetweentupleinternal( graphtype* g, neighborstype* ns, VERTEX_t v1, VERTEX_t v2, std::vector<VERTEX_t> existingpath, std::vector<VERTEX_t>& out )
{
    if (v1 == v2)
    {
        out = existingpath;
        return;
    }
    auto g2 = new graphtype(g->dim);
    copygraph( g, g2 );
    // int res = 0;
    for (VERTEX_t j = 0; j < ns->degrees[v2]; ++j)
    {
        VERTEX_t v3 = ns->neighborslist[v2*g->dim + j];
        g2->am->view.clear_edge(v2,v3);
        // g2->am[v2*g->dim + v3] = false;
        // g2->am[v3*g->dim + v2] = false;
    }
    auto ns2 = new neighborstype(g2);

    for (VERTEX_t i = 0; i < ns->degrees[v2]; ++i) {
        // copygraph( g, g2 );
        VERTEX_t v = ns->neighborslist[v2*g->dim + i];
        // existingpath.insert(existingpath.begin(),v);

        existingpath.push_back(v);
        if (v == v1) {
            out = existingpath;
            break;
        }
        // g2->adjacencymatrix[v2*g->dim + v] = false;
        // g2->adjacencymatrix[v*g->dim + v2] = false;
        // auto ns2 = new neighborstype(g2);
        pathbetweentupleinternal(g2,ns2, v1,v,existingpath, out);
        existingpath.resize(existingpath.size()-1);
        // .erase(existingpath.begin(),existingpath.begin()+1);
    }
    delete ns2;
    delete g2;
}

static void pathsoneiterationinternal( const graphtype* g, const neighborstype* ns, std::vector<std::vector<VERTEX_t>>& existingpaths, const VERTEX_t length ) {
    std::vector<std::vector<VERTEX_t>> toadd {};
    for (auto p : existingpaths) {
        if (p.size() != length)
            continue; // don't compute the abbreviated paths or the new paths from this iteration
        for (VERTEX_t j = 0; j < ns->degrees[p.back()]; ++j) {
            auto a = ns->neighborslist[p.back()*g->dim + j];
            bool visited = false;
            for (VERTEX_t k = 0; !visited && k < p.size(); ++k)
                visited = p[k] == a;
            if (!visited) {
                auto newp = p;
                newp.push_back(a);
                toadd.push_back(newp);
            }
        }
    }
    for (auto p : toadd)
        existingpaths.push_back(p);
}

void pathsbetweentuples( graphtype* g, neighborstype* ns, VERTEX_t v1, VERTEX_t v2, std::vector<std::vector<VERTEX_t>>& out )
{
    // std::cout << "v1 == " << v1 << ", v2 == " << v2 << "\n";
    std::vector<VERTEX_t> existingpath {};
    existingpath.push_back(v1);
    pathsbetweentuplesinternal( g, ns, v2, v1, existingpath, out );
}

void pathbetweentuple( graphtype* g, neighborstype* ns, VERTEX_t v1, VERTEX_t v2, std::vector<VERTEX_t>& out )
{
    // std::cout << "v1 == " << v1 << ", v2 == " << v2 << "\n";
    std::vector<VERTEX_t> existingpath {};
    existingpath.push_back(v1);
    pathbetweentupleinternal( g, ns, v2, v1, existingpath, out );
}

void shortpathbetweentuple( const graphtype* g, const neighborstype* ns, const VERTEX_t v1, const VERTEX_t v2, std::vector<VERTEX_t>& out ) {
    std::vector<std::vector<VERTEX_t>> existingpaths {{v1}};
    VERTEX_t length = 1;
    bool found = v1 == v2;
    while (!found && length < g->dim) {
        pathsoneiterationinternal( g, ns, existingpaths, length );
        for (auto p : existingpaths) {
            if (p.back() == v2) {
                out = p;
                return;
            }
        }
        length++;
    }
    if (found)
        out = {v1};
    else
        out = {};
    return;
}

static size_t cyclesvcountinternal( graphtype* g, neighborstype* ns, VERTEX_t v1, VERTEX_t v2) {

    if (v1 == v2)
        return 1;
    auto g2 = new graphtype(g->dim);
    //copygraph( g, g2 );
    size_t res = 0;
    copygraph( g, g2 );
    for (VERTEX_t j = 0; j < ns->degrees[v1]; ++j)
    {
        VERTEX_t v3 = ns->neighborslist[v1*g->dim + j];
        g2->am->view.clear_edge(v1,v3);
        // g2->am[v1*g->dim + v3] = false;
        // g2->am[v3*g->dim + v1] = false;
    }
    auto ns2 = new neighborstype(g2);
    for (VERTEX_t i = 0; i < ns->degrees[v1]; ++i) {
        VERTEX_t v = ns->neighborslist[v1*g->dim + i];
        // g2->adjacencymatrix[v1*g->dim + v] = false;
        // g2->adjacencymatrix[v*g->dim + v1] = false;
        res += pathsbetweencount(g2,ns2, v,v2);
        // delete ns2;
    }
    delete g2;
    delete ns2;
    return res;
}


AUTCOUNT_t cyclesvcount( graphtype* g, neighborstype* ns, const VERTEX_t v1 )
{
    auto g2 = new graphtype(g->dim);
    //copygraph( g, g2 );
    AUTCOUNT_t res = 0;
    copygraph( g, g2 );
    for (VERTEX_t i = 0; i < ns->degrees[v1]; ++i) {
        VERTEX_t v = ns->neighborslist[v1*g->dim + i];
        g2->am->view.clear_edge(v1,v);
        // g2->am[v1*g->dim + v] = false;
        // g2->am[v*g->dim + v1] = false;

        auto ns2 = new neighborstype(g2);

        res += cyclesvcountinternal(g2,ns2, v,v1);
        // for (VERTEX_t j = 0; j < ns->degrees[v]; ++j)
        // {
            // vertextype v3 = ns->neighborslist[v*g->dim + j];
            // g2->adjacencymatrix[v*g->dim + v3] = false;
            // g2->adjacencymatrix[v3*g->dim + v] = false;
        // }
        delete ns2;
    }
    delete g2;
    return res;
}



#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {
    void cyclesvset_bits_rec(const uint64_t* __restrict adj,
                             size_t words_per_row,
                             VERTEX_t root_v,
                             VERTEX_t first_neighbor,
                             VERTEX_t curr,
                             uint64_t* __restrict visited_bits,
                             std::vector<VERTEX_t>& path,
                             std::vector<std::vector<VERTEX_t>>& out)
    {
        const uint64_t* __restrict row = adj + static_cast<size_t>(curr) * words_per_row;
        const uint64_t root_mask = 1ULL << (root_v & 63);

        // Emit [root_v, first_neighbor, ..., curr] without repeating `root_v` at the end
        if (path.size() >= 3 && first_neighbor < curr && (row[root_v >> 6] & root_mask) != 0) {
            out.push_back(path);
        }

        // Extend simple path to unvisited neighbors
        for (size_t w = 0; w < words_per_row; ++w) {
            uint64_t unvisited_neighbors = row[w] & ~visited_bits[w];
            const size_t base = w << 6;

            while (unvisited_neighbors != 0) {
                const VERTEX_t next_v = static_cast<VERTEX_t>(base + std::countr_zero(unvisited_neighbors));
                const uint64_t next_mask = 1ULL << (next_v & 63);

                visited_bits[w] |= next_mask;
                path.push_back(next_v);

                cyclesvset_bits_rec(adj, words_per_row, root_v, first_neighbor, next_v, visited_bits, path, out);

                path.pop_back();
                visited_bits[w] &= ~next_mask;

                unvisited_neighbors &= (unvisited_neighbors - 1);
            }
        }
    }


} // namespace

void cyclesvset(const graphtype* g, const neighborstype* /*ns*/, VERTEX_t v, std::vector<std::vector<VERTEX_t>>& out)
{
    if (!g || v >= g->dim) {
        return;
    }

    const size_t words_per_row = g->am->view.words_per_row;
    const uint64_t* __restrict adj = g->am->view.data;
    const uint64_t* __restrict v_row = adj + static_cast<size_t>(v) * words_per_row;

    std::vector<uint64_t> visited_bits(words_per_row, 0ULL);
    visited_bits[v >> 6] |= (1ULL << (v & 63)); // Keep `v` marked visited so paths stay simple

    std::vector<VERTEX_t> path;
    path.reserve(g->dim);
    path.push_back(v);

    // Iterate over all neighbors `v1` of `v` via bitmask
    for (size_t w = 0; w < words_per_row; ++w) {
        uint64_t v_neighbors = v_row[w];
        const size_t base = w << 6;

        while (v_neighbors != 0) {
            const VERTEX_t v1 = static_cast<VERTEX_t>(base + std::countr_zero(v_neighbors));
            const uint64_t v1_mask = 1ULL << (v1 & 63);

            visited_bits[w] |= v1_mask;
            path.push_back(v1);

            cyclesvset_bits_rec(adj, words_per_row, v, v1, v1, visited_bits.data(), path, out);

            path.pop_back();
            visited_bits[w] &= ~v1_mask;

            v_neighbors &= (v_neighbors - 1);
        }
    }
}



/*
void cyclesvset( graphtype* g, neighborstype* ns, VERTEX_t v, std::vector<std::vector<VERTEX_t>>& out )
{
    auto g2 = new graphtype(g->dim);
    std::vector<std::vector<VERTEX_t>> internalout {};

    copygraph( g, g2 );
    for (VERTEX_t i = 0; i < ns->degrees[v]; ++i) {
        VERTEX_t v1 = ns->neighborslist[v*g->dim + i];
        g2->am->view.clear_edge(v1,v);
        // g2->am[v1*g->dim + v] = false;
        // g2->am[v*g->dim + v1] = false;

        auto ns2 = new neighborstype(g2);

        pathsbetweentuples(g2,ns2, v,v1, out);

        // for (VERTEX_t j = 0; j < ns->degrees[v1]; ++j)
        // {
            // vertextype v3 = ns->neighborslist[v1*g->dim + j];
            // g2->adjacencymatrix[v1*g->dim + v3] = false;
            // g2->adjacencymatrix[v3*g->dim + v1] = false;
        // }
        delete ns2;
    }
    for (auto p : out)
        p.push_back(v);

    delete g2;
}*/

void cyclesset( graphtype* g, neighborstype* ns, std::vector<std::vector<VERTEX_t>>& out )
{
    auto g2 = new graphtype(g->dim);
    std::vector<std::vector<VERTEX_t>> internalout {};

    copygraph( g, g2 );

    VERTEX_t v = 0;
    while (v < g->dim)
    {
        for (VERTEX_t i = 0; i < ns->degrees[v]; ++i) {
            VERTEX_t v1 = ns->neighborslist[v*g->dim + i];
            g2->am->view.clear_edge(v1,v);
            // g2->am[v1*g->dim + v] = false;
            // g2->am[v*g->dim + v1] = false;

            auto ns2 = new neighborstype(g2);

            pathsbetweentuples(g2,ns2, v,v1, out);

            // for (VERTEX_t j = 0; j < ns->degrees[v1]; ++j)
            // {
            // vertextype v3 = ns->neighborslist[v1*g->dim + j];
            // g2->adjacencymatrix[v1*g->dim + v3] = false;
            // g2->adjacencymatrix[v3*g->dim + v1] = false;
            // }
            delete ns2;
        }
        for (auto p : out)
            p.push_back(v);
        ++v;
    }
    delete g2;
}


AUTCOUNT_t cyclescount( graphtype* g, neighborstype* ns )
{
    auto g2 = new graphtype(g->dim);
    //copygraph( g, g2 );
    AUTCOUNT_t res = 0;
    copygraph( g, g2 );
    VERTEX_t v1 = 0;
    while (v1 < g->dim)
    {
        for (VERTEX_t i = 0; i < ns->degrees[v1]; ++i) {
            VERTEX_t v = ns->neighborslist[v1*g->dim + i];
            g2->am->view.clear_edge(v1,v);
            // g2->am[v1*g->dim + v] = false;
            // g2->am[v*g->dim + v1] = false;

            auto ns2 = new neighborstype(g2);

            res += cyclesvcountinternal(g2,ns2, v,v1);
            // for (VERTEX_t j = 0; j < ns->degrees[v]; ++j)
            // {
            // vertextype v3 = ns->neighborslist[v*g->dim + j];
            // g2->adjacencymatrix[v*g->dim + v3] = false;
            // g2->adjacencymatrix[v3*g->dim + v] = false;
            // }
            delete ns2;
        }
        ++v1;
    }
    delete g2;
    return res;
}

void walksinternal( const graphtype* g, const neighborstype* ns, const AUTCOUNT_t n, std::vector<VERTEX_t>& walkvar,
    const VERTEX_t b, std::vector<std::vector<VERTEX_t>>& out )
{
    if (n == 0) {
        if (g->am->view.get_edge(b,walkvar[walkvar.size()-1]))
        {
            auto walkvar2(walkvar);
            walkvar2.push_back(b);
            out.push_back(walkvar2);
        }
        return;
    }

    for (VERTEX_t c = 0; c < g->dim; ++c)
    {
        if (g->am->view.get_edge(c,walkvar[walkvar.size()-1]))
        {
            auto walkvar2(walkvar);
            walkvar2.push_back(c);
            walksinternal( g, ns, n - 1, walkvar2, b, out);
        }
    }
    return;
}



std::vector<std::vector<VERTEX_t>> walks( const graphtype* g, const neighborstype* ns,
    const AUTCOUNT_t n, const VERTEX_t a, const VERTEX_t b )
{
    std::vector<std::vector<VERTEX_t>> out {};
    if (n > 0 && (n > 1 || a == b))
    {
        std::vector<VERTEX_t> walkvar = {a};
        if (n > 1)
            walksinternal(g,ns,n-1,walkvar,b,out);
        else
            out.push_back(walkvar);
    }
    return out;
}


void verticesconnectedlist( const graphtype* g, const neighborstype* ns, VERTEX_t* partitions, VERTEX_t* pindices  )
{
    VERTEX_t lead = 0;
    const VERTEX_t d = g->dim;
    const VERTEX_t pfactor = d;
    if (d == 0)
        return;
    for (VERTEX_t i = 0; i < d; ++i)
    {
        partitions[i*pfactor + pindices[i]] = i;
        ++pindices[i];
    }
    bool changed;
    while (changed || lead+1 < d)
    {
        ++lead;
        changed = false;
        if (lead >= d)
            lead = 1;
        // for (VERTEX_t i = 0; i < d; ++i)
        // {
            // std::cout << i << ": ";
            // for (VERTEX_t j = 0; j < pindices[i]; ++j)
                // std::cout << partitions[i*pfactor + j] << " ";
            // std::cout << std::endl;
        // }
        // std::cout << std::endl;

        for (VERTEX_t j = 0; j < pindices[lead]; ++j)
            for (VERTEX_t i = 0; (i < lead) && !changed; ++i)
            {
                for (VERTEX_t k = 0; k < pindices[i] && !changed; ++k)
                {
                    auto v1 = partitions[lead*pfactor + j];
                    auto v2 = partitions[i*pfactor + k];
                    if (g->am->view.get_edge(v1,v2))
                    {
                        if (pindices[i] + pindices[lead] > pfactor)
                        {
                            auto elts = new bool[d];
                            memset(elts,false,sizeof(bool)*d);
                            for (VERTEX_t l = 0; l < pindices[i]; ++l)
                                elts[partitions[i*pfactor+l]] = true;
                            for (VERTEX_t l = 0; l < pindices[lead]; ++l)
                                elts[partitions[lead*pfactor+l]] = true;
                            pindices[i] = 0;;
                            for (VERTEX_t l = 0; l < d; ++l)
                                if (elts[l])
                                {
                                    partitions[i*pfactor + pindices[i]] = l;
                                    pindices[i]++;
                                }
                            delete[] elts;
                        } else
                        {
                            for (VERTEX_t l = 0; l < pindices[lead]; ++l)
                                partitions[i*pfactor + pindices[i] + l] = partitions[lead*pfactor + l];
                            pindices[i] += pindices[lead];
                        }
                        pindices[lead] = 0;
                        changed = true;
                        lead = i;
                    }
                }
            }
    }
}

void verticesconnectedmatrix( BOOL_t* out, const graphtype* g, const neighborstype* ns )
{
    const VERTEX_t dim = g->dim;
    const VERTEX_t pfactor = dim;
    auto partitions = (VERTEX_t*)malloc(dim*pfactor*sizeof(VERTEX_t));
    if (!partitions)
    {
        std::cerr << "Error allocating enough memory in call to verticesconnectedmatrix\n";
        exit(1);
    }
    memcpy(partitions,ns->neighborslist,dim*pfactor*sizeof(VERTEX_t));
    auto pindices = static_cast<VERTEX_t*>(malloc(dim * sizeof(VERTEX_t)));
    memcpy(pindices,ns->degrees,dim*sizeof(VERTEX_t));
    verticesconnectedlist( g, ns, partitions, pindices );

    memset(out,0,dim*dim*sizeof(bool));
    for (VERTEX_t i = 0; i < dim; ++i)
        for (VERTEX_t j = 0; j < pindices[i]; ++j)
            for (VERTEX_t k = j; k < pindices[i]; ++k)
            {
                auto v1 = partitions[i*pfactor + j];
                auto v2 = partitions[i*pfactor + k];
                out[v1*dim + v2] = true;
                out[v2*dim + v1] = true;
            }
    delete pindices;
    delete partitions;
}


void connectedpartition(graphtype *g, neighborstype *ns, std::vector<BOOL_t*>& outv) {
    VERTEX_t dim = g->dim;
    outv.clear();
    if (dim == 0)
        return;

    auto visited = static_cast<VERTEX_t*>(malloc(dim * sizeof(VERTEX_t)));
    auto catalogued = static_cast<BOOL_t*>(malloc(dim * sizeof(BOOL_t)));

    memset(catalogued,false,dim*sizeof(BOOL_t));
    for (VERTEX_t i = 0; i < dim; ++i)
    {
        visited[i] = EMPTY_VERTEX;
    }

    visited[0] = 0;
    VERTEX_t res = 1;
    BOOL_t allvisited = false;
    while (!allvisited)
    {
        BOOL_t changed = false;
        for (VERTEX_t i = 0; i < dim; ++i)
        {
            if (visited[i] != EMPTY_VERTEX)
            {
                for (VERTEX_t j = 0; j < ns->degrees[i]; ++j)
                {
                    VERTEX_t nextv = ns->neighborslist[i*dim+j];
                    // loop = if a neighbor of vertex i is found in visited
                    // and that neighbor is not the origin of vertex i

                    if (visited[nextv] == EMPTY_VERTEX)
                    {
                        visited[nextv] = i;
                        changed = true;
                    }
                }
            }
        }
        if (!changed) {
            allvisited = true;
            VERTEX_t firstunvisited = 0;
            auto elts = new BOOL_t[dim];
            memset(elts,false,dim*sizeof(BOOL_t));
            for (int k = 0; k < dim; ++k)
            {
                if (visited[k] != EMPTY_VERTEX)
                {
                    elts[k] = !catalogued[k];
                    catalogued[k] = true;
                }
            }
            outv.push_back(elts);
            while( allvisited && firstunvisited < dim)
            {
                allvisited = allvisited && (visited[firstunvisited] != EMPTY_VERTEX);
                ++firstunvisited;
            }
            if (allvisited)
            {
                free (visited);
                return;
            }
            res++;
            visited[firstunvisited-1] = firstunvisited-1;
            changed = true;
        }
    }
}

#ifdef BITPACKED


void graphcomplement(const graphtype* src_g, graphtype* dst_g)
{
    if (!src_g || !dst_g || src_g->dim != dst_g->dim) {
        return;
    }

    const size_t dim = static_cast<size_t>(src_g->dim);
    if (dim == 0) {
        return;
    }

    const size_t wpr = src_g->am->view.words_per_row;
    const uint64_t* __restrict src = src_g->am->view.data;
    uint64_t* __restrict dst = dst_g->am->view.data;

    // Mask for valid bits in the final 64-bit word of each row
    const unsigned rem = dim & 63;
    const uint64_t last_word_mask = (rem == 0) ? ~0ULL : ((1ULL << rem) - 1);

    for (size_t u = 0; u < dim; ++u) {
        const uint64_t* __restrict srow = src + u * wpr;
        uint64_t* __restrict drow = dst + u * wpr;

        // 1. Invert full 64-bit words
        for (size_t w = 0; w + 1 < wpr; ++w) {
            drow[w] = ~srow[w];
        }

        // 2. Invert final word and mask off unused padding bits >= dim
        drow[wpr - 1] = (~srow[wpr - 1]) & last_word_mask;

        // 3. Clear diagonal bit (u, u) so complement has no self-loops
        drow[u >> 6] &= ~(1ULL << (u & 63));
    }
}
#else

graphtype* graphcomplement( const graphtype* g, const neighborstype* ns )
{
    auto res = new graphtype(g->dim);
    for (VERTEX_t i = 0; i < g->dim; ++i)
    {
        for (VERTEX_t j = i+1; j < g->dim; ++j)
        {
            res->am->view.write_edge(i,j,!g->am->view.get_edge(i,j));
            // res->am[i*g->dim+j] = !g->am[i*g->dim+j];
            // res->am[j*g->dim+i] = !g->am[j*g->dim+i];
        }
    }
    return res;
}

#endif
