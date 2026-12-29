%CAPTURE_CONTAINERS_KMEANS Capture MATLAB TCL reference values for:
%  kdTree.findmBestNN   containers.kd_tree.KDTree.query
%  kdTree.rangeQuery    containers.kd_tree.KDTree.query_box
%  kdTree.rangeCount    containers.kd_tree.KDTree.count_box
%  metricTree.searchRadius  containers.vptree.VPTree.query_radius
%  kMeanspp             clustering.kmeans.kmeans
%
%Captured with MATLAB R2026a against matlab-tcl a9acd8f. kdTree and
%metricTree ran their MATLAB implementations (kdTreeCPPInt and
%metricTreeCPPInt are not compiled); kMeanspp is a .m file. Query results
%whose order depends on the tree layout (rangeQuery, searchRadius) are
%written sorted. kMeanspp starts from random points, so it is captured on
%well-separated clusters, where every start reaches the same partition;
%rng(1) only makes the capture repeatable. Its clusters are written in
%ascending order of the first coordinate of their means.
%
%Format: one line per quantity, case,key,nRow,nCol,v1,v2,... values row-major,
%%.17g; indices are 0-based. An empty result is written as a 0x0 quantity.
%Files:
%  kdtree.csv     data (N x k), queries and m (knn), idx and distSq; boxes
%                 (boxMin, boxMax rows) with per-box sorted indices and counts
%  metrictree.csv data, query points, radius, per-query sorted indices
%  kmeans.csv     data, K, mu (K x zDim, sorted), w, cost, labels (matching
%                 the sorted clusters), P1..PK

if(~exist('OUTPUT_DIR','var'))
    error('Set OUTPUT_DIR before running.');
end
assert(~exist('kdTreeCPPInt','file')&&~exist('metricTreeCPPInt','file'),...
    'Capture the MATLAB implementations, not the C++ ones.');

fid=fopen(fullfile(OUTPUT_DIR,'kdtree.csv'),'w');
%Continuous data, and integer-valued data with repeated coordinates so that
%points fall exactly on box faces.
rng(3);
sets={'gauss3',randn(3,200);
      'grid2',floor(10*rand(2,150))};
for s=1:size(sets,1)
    name=sets{s,1};
    data=sets{s,2};
    [k,N]=size(data);
    tree=kdTree(k,N);
    tree.buildTreeFromBatch(data);
    writeQ(fid,name,'data',data.');
    queries=randn(k,6)*2+mean(data,2);
    m=5;
    [idx,distSq]=tree.findmBestNN(queries,m);
    writeQ(fid,name,'queries',queries.');
    writeQ(fid,name,'m',m);
    writeQ(fid,name,'knnIdx',(idx-1).');
    writeQ(fid,name,'knnDistSq',distSq.');
    boxMin=[min(data,[],2)-1,mean(data,2)-1,floor(mean(data,2)),mean(data,2)+100];
    boxMax=[max(data,[],2)+1,mean(data,2)+1,floor(mean(data,2))+2,mean(data,2)+101];
    writeQ(fid,name,'boxMin',boxMin.');
    writeQ(fid,name,'boxMax',boxMax.');
    found=tree.rangeQuery(boxMin,boxMax);
    counts=tree.rangeCount(boxMin,boxMax);
    for b=1:size(boxMin,2)
        writeQ(fid,name,sprintf('box%d',b),sort(found(b,:)-1));
    end
    writeQ(fid,name,'counts',counts(:).');
end
fclose(fid);

fid=fopen(fullfile(OUTPUT_DIR,'metrictree.csv'),'w');
rng(4);
data=randn(3,250);
[k,N]=size(data);
tree=metricTree(k,N);
tree.buildTreeFromBatch(data);
queries=randn(k,5);
radius=0.8;
writeQ(fid,'vp','data',data.');
writeQ(fid,'vp','queries',queries.');
writeQ(fid,'vp','radius',radius);
for q=1:size(queries,2)
    found=tree.searchRadius(queries(:,q),radius);
    writeQ(fid,'vp',sprintf('found%d',q),sort(found(1,:)-1));
end
fclose(fid);

fid=fopen(fullfile(OUTPUT_DIR,'kmeans.csv'),'w');
rng(5);
centers=[0,0; 10,0; 0,10; 10,10].';
z=[];
for c=1:size(centers,2)
    z=[z,centers(:,c)+0.5*randn(2,40)]; %#ok<AGROW>
end
K=4;
[mu,P,w,cost,partition]=kMeanspp(z,K);
[~,order]=sort(mu(1,:)+1e-6*mu(2,:));
relabel=zeros(K,1);
relabel(order)=0:(K-1);
writeQ(fid,'km','data',z.');
writeQ(fid,'km','K',K);
writeQ(fid,'km','mu',mu(:,order).');
writeQ(fid,'km','w',w(order).');
writeQ(fid,'km','cost',cost);
writeQ(fid,'km','labels',relabel(partition).');
for c=1:K
    writeQ(fid,'km',sprintf('P%d',c),P(:,:,order(c)));
end
fclose(fid);

function writeQ(fid,name,key,M)
    fprintf(fid,'%s,%s,%d,%d',name,key,size(M,1),size(M,2));
    M=M.';
    for v=M(:).'
        fprintf(fid,',%.17g',v);
    end
    fprintf(fid,'\n');
end
