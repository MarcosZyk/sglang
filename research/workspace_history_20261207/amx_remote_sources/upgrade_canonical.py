from pathlib import Path
assert Path('/.dockerenv').exists()
p=Path('/workspace/research/kda_system/kda_system.cpp');s=p.read_text();Path('/workspace/reports/kda_system/source_before_canonical.cpp').write_text(s)
s=s.replace('q.device().is_cpu() && q.scalar_type()', 'q.device().is_cpu() && k.device().is_cpu() && v.device().is_cpu() && g.device().is_cpu() && beta.device().is_cpu() && states.device().is_cpu() && indices.device().is_cpu() && cu.device().is_cpu() && q.scalar_type()',1)
s=s.replace('indices.scalar_type()==at::kInt && indices.is_contiguous() && cu.scalar_type()==at::kInt', 'indices.dim()==1 && cu.dim()==1 && indices.scalar_type()==at::kInt && indices.is_contiguous() && cu.scalar_type()==at::kInt',1)
s=s.replace('mode>=0 && mode<=7','mode>=0 && mode<=8',1)
s=s.replace('(cp[n+1]-cp[n]<=32?2:0)', '(cp[n+1]-cp[n]<=16?2:8)',1)
s=s.replace('for(int key=0;key<D;++key)for(int value=0;value<D;++value)z.s[key*D+value]=state[value*D+key];','if(selected!=8)for(int key=0;key<D;++key)for(int value=0;value<D;++value)z.s[key*D+value]=state[value*D+key];',1)
s=s.replace('bool amx=selected==0 || selected==4;bool dense=selected>=4;', 'bool canonical=selected==8;bool amx=selected==0 || selected==4 || canonical;bool dense=selected==4 || selected==5;',1)
s=s.replace('mm(2*m,D,D,z.r.data(),D,z.s.data(),D,z.inter.data(),D,false,amx,z.rb.data(),z.bp.data());', '''if(canonical){
      // Incoming state read: pack canonical S[V,K] directly as VNNI S^T[K,V].
      alignas(64) int offsets[16];for(int lane=0;lane<16;++lane)offsets[lane]=lane*D;
      auto offv=_mm512_load_si512(offsets);
      for(int k0=0;k0<D;k0+=2)for(int v0=0;v0<D;v0+=16){
       auto a=(__m256i)_mm512_cvtneps_pbh(_mm512_i32gather_ps(offv,state+v0*D+k0,4));
       auto b=(__m256i)_mm512_cvtneps_pbh(_mm512_i32gather_ps(offv,state+v0*D+k0+1,4));
       auto lo=_mm256_unpacklo_epi16(a,b),hi=_mm256_unpackhi_epi16(a,b);
       _mm256_storeu_si256((__m256i*)(z.bp.data()+k0*D+2*v0),_mm256_permute2x128_si256(lo,hi,0x20));
       _mm256_storeu_si256((__m256i*)(z.bp.data()+k0*D+2*v0+16),_mm256_permute2x128_si256(lo,hi,0x31));
      }
      for(int i=0;i<2*m;++i)for(int d=0;d<D;d+=16)_mm256_storeu_si256((__m256i*)(z.rb.data()+i*D+d),(__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(z.r.data()+i*D+d)));
      at::native::cpublas::brgemm(2*m,D,D,D,D,D,false,z.rb.data(),z.bp.data(),z.inter.data());
     }else mm(2*m,D,D,z.r.data(),D,z.s.data(),D,z.inter.data(),D,false,amx,z.rb.data(),z.bp.data());''',1)
old='''     // Outgoing state: channelwise decay plus one multirow delta update.
''';s=s.replace(old,'''     if(canonical){
      // Fused reverse decay scan and BF16/VNNI construction, no K_weighted FP32 matrix.
      std::fill(z.bp.begin(),z.bp.end(),BF(0));std::fill(z.kb.begin(),z.kb.end(),BF(0));
      alignas(64) float tail[D];std::fill(tail,tail+D,1.f);
      for(int j=m-1;j>=0;--j)for(int d=0;d<D;d+=16){
       auto w=_mm512_mul_ps(_mm512_loadu_ps(z.k.data()+j*D+d),_mm512_load_ps(tail+d));
       _mm512_store_ps(tail+d,_mm512_mul_ps(_mm512_load_ps(tail+d),_mm512_loadu_ps(z.e.data()+j*D+d)));
       if(j%2)_mm512_storeu_ps(z.kend.data()+d,w);
       else{
        auto a=(__m256i)_mm512_cvtneps_pbh(w);auto b=(__m256i)_mm512_cvtneps_pbh(j+1<m?_mm512_loadu_ps(z.kend.data()+d):_mm512_setzero_ps());
        auto lo=_mm256_unpacklo_epi16(a,b),hi=_mm256_unpackhi_epi16(a,b);
        _mm256_storeu_si256((__m256i*)(z.bp.data()+j*D+2*d),_mm256_permute2x128_si256(lo,hi,0x20));
        _mm256_storeu_si256((__m256i*)(z.bp.data()+j*D+2*d+16),_mm256_permute2x128_si256(lo,hi,0x31));
       }
      }
      alignas(64) int offsets[16];for(int lane=0;lane<16;++lane)offsets[lane]=lane*D;auto offv=_mm512_load_si512(offsets);
      for(int value=0;value<D;++value)for(int j=0;j<m;j+=16){int count=std::min(16,m-j);__mmask16 mask=(1u<<count)-1;
       auto vals=_mm512_mask_i32gather_ps(_mm512_setzero_ps(),mask,offv,z.delta.data()+j*D+value,4);
       _mm256_storeu_si256((__m256i*)(z.kb.data()+value*C+j),(__m256i)_mm512_cvtneps_pbh(vals));
      }
      for(int value=0;value<D;++value)for(int d=0;d<D;d+=16)_mm512_storeu_ps(state+value*D+d,_mm512_mul_ps(_mm512_loadu_ps(state+value*D+d),_mm512_load_ps(tail+d)));
      at::native::cpublas::brgemm(D,D,C,C,D,D,true,z.kb.data(),z.bp.data(),state);
      continue;
     }
     // Outgoing state: channelwise decay plus one multirow delta update.
''',1)
s=s.replace('for(int value=0;value<D;++value)for(int key=0;key<D;++key)state[value*D+key]=z.s[key*D+value];','if(selected!=8)for(int value=0;value<D;++value)for(int key=0;key<D;++key)state[value*D+key]=z.s[key*D+value];',1)
s=s.replace('// mode3 transpose/materialize AMX control; mode4 SIMD direct packing to isolate conversion.', '// mode3 transpose/materialize AMX control; mode4 alias of mode0. Use an ISA cap for conversion attribution.')
s=s.replace('k.device().is_cpu() && k.scalar_type()==at::kFloat', 'k.device().is_cpu() && delta.device().is_cpu() && alpha.device().is_cpu() && idx.device().is_cpu() && cu.device().is_cpu() && k.scalar_type()==at::kFloat',1 if False else 0) if False else s
# targeted checks in update, leaving unused historical outgoing helper unchanged
start=s.index('at::Tensor update(');pre=s[:start];rest=s[start:]
rest=rest.replace('k.device().is_cpu() && k.scalar_type()', 'k.device().is_cpu() && delta.device().is_cpu() && alpha.device().is_cpu() && idx.device().is_cpu() && cu.device().is_cpu() && k.scalar_type()',1)
rest=rest.replace('idx.scalar_type()==at::kInt && cu.scalar_type()', 'idx.dim()==1 && cu.dim()==1 && idx.scalar_type()==at::kInt && cu.scalar_type()',1)
p.write_text(pre+rest)
v=Path('/workspace/research/kda_system/validate.py');t=v.read_text().replace('[0,1,2,3,4,5,6,7]', '[0,1,2,3,4,5,6,7,8]');v.write_text(t)
# Strengthen per-active-slot parity rather than diluting state errors by idle pool capacity.
v=Path('/workspace/research/kda_system/bench.py');t=v.read_text().replace('error(result,update_ref)', 'error(result[:B],update_ref[:B])').replace('error(result[1],refstate)', 'error(result[1][:B],refstate[:B])');v.write_text(t)
